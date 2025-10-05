# toy_relift.py  —— 最小可运行 demo（教学用）
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----- config -----
MODEL_NAME = "distilgpt2"   # toy model，换成更大模型需更多资源
RL_BATCH = 2        # 每个 RL step 用几个 prompt（示例）
ROLLOUTS = 4        # 每个 prompt 的采样次数 N（用于判断 acc）
MAX_NEW_TOKENS = 32
SFT_TRIGGER_M = 4   # BufferFT 达到 M 就做一次 SFT
RL_LR = 1e-5
SFT_LR = 1e-5
STEPS = 200
# ------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
model.train()

optimizer = torch.optim.AdamW(model.parameters(), lr=RL_LR)

# toy dataset & demonstrations (在真实场景中，demonstrations 来自更强模型或人工)
prompts = [
    "Compute: 2 + 2 =",
    "Compute: 7 * 8 =",
    "Compute: 13 + 29 =",
    "Compute: 123 + 987 ="
]
# gold answers 与 high-quality CoT（演示）
gold = {
    "Compute: 2 + 2 =": "4",
    "Compute: 7 * 8 =": "56",
    "Compute: 13 + 29 =": "42",
    "Compute: 123 + 987 =": "1110"
}
# 简易 CoT（demo），真实训练应用更详细 chain-of-thought
demos = {q: f"Thought: do the arithmetic. Answer: {gold[q]}" for q in prompts}

# buffer for hardest examples
buffer_ft = []

# simple reward: 1 if gold answer appears in generated text, else 0
def reward_fn(gen_text, gold_answer):
    return 1.0 if gold_answer.strip() in gen_text.strip() else 0.0

# sample one continuation with stepwise sampling and return sum(log probs) & text
def sample_one(prompt, max_new_tokens=MAX_NEW_TOKENS):
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    gen_ids = input_ids.clone()
    sum_logp = 0.0
    for _ in range(max_new_tokens):
        outputs = model(gen_ids)
        logits = outputs.logits[:, -1, :]  # (1, vocab)
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)  # (1,1)
        # log prob of chosen token
        token_logp = torch.log(probs.gather(1, next_token).clamp(min=1e-12)).squeeze()
        sum_logp = sum_logp + token_logp
        gen_ids = torch.cat([gen_ids, next_token], dim=-1)
        # optional stop: if EOS generated (distilgpt2 may not have pad/eos), skip for simplicity
    text = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
    return text, sum_logp  # sum_logp is a scalar tensor (requires grad)

# training loop (toy)
running_baseline = 0.0
baseline_beta = 0.99

for step in range(1, STEPS + 1):
    # pick a small RL batch
    batch_q = random.sample(prompts, RL_BATCH)
    all_seq_logps = []   # list of tensors (num_rollouts per prompt)
    all_rewards = []
    hardest_flags = []

    # 对每个 prompt 做 ROLLOUTS 次采样
    for q in batch_q:
        seq_logps = []
        rewards = []
        for _ in range(ROLLOUTS):
            text, sum_logp = sample_one(q)
            r = reward_fn(text, gold[q])
            seq_logps.append(sum_logp)    # tensor (scalar)
            rewards.append(r)
        all_seq_logps.append(seq_logps)
        all_rewards.append(rewards)
        # acc(q) = fraction of correct among rollouts
        acc_q = sum(rewards) / float(ROLLOUTS)
        is_hardest = (acc_q == 0.0)
        hardest_flags.append(is_hardest)
        if is_hardest:
            # collect demonstration (in production: call stronger model / human)
            s = demos[q]
            # filter: ensure demo's extracted answer == gold (示例中本来就满足)
            if gold[q].strip() in s:
                buffer_ft.append((q, s))

    # ----- RL update (very simplified policy gradient using rollouts) -----
    # construct losses: for each prompt, normalize advantages within its rollouts (like GRPO idea)
    rl_losses = []
    for seq_logps, rewards in zip(all_seq_logps, all_rewards):
        Rs = torch.tensor(rewards, dtype=torch.float32, device=device)
        if Rs.std().item() < 1e-6:
            advs = (Rs - Rs.mean()).to(device)  # avoid div by zero
        else:
            advs = ((Rs - Rs.mean()) / (Rs.std() + 1e-8)).to(device)
        # seq_logps is list of scalar tensors — stack
        logps = torch.stack(seq_logps)  # shape (N,)
        # policy objective: maximize E[adv * logpi] -> minimize -adv*logpi
        loss = - (advs * logps).mean()
        rl_losses.append(loss)
    if len(rl_losses) > 0:
        optimizer.zero_grad()
        total_rl_loss = torch.stack(rl_losses).mean()
        total_rl_loss.backward()
        optimizer.step()

    # ----- Interleaved SFT: if buffer big enough -> do one SFT step -----
    if len(buffer_ft) >= SFT_TRIGGER_M:
        # sample a small batch
        batch = [buffer_ft.pop(0) for _ in range(SFT_TRIGGER_M)]
        sft_losses = []
        optimizer.zero_grad()
        for (q, s) in batch:
            # build input = q + s, but only compute CE loss on s tokens
            enc_q = tokenizer(q, return_tensors="pt")
            q_len = enc_q.input_ids.size(1)
            enc = tokenizer(q + " " + s, return_tensors="pt", truncation=True, max_length=512).to(device)
            labels = enc.input_ids.clone()
            labels[:, :q_len] = -100  # ignore prompt tokens
            outputs = model(**enc, labels=labels)
            sft_losses.append(outputs.loss)
        if len(sft_losses) > 0:
            sft_loss = torch.stack(sft_losses).mean()
            sft_loss.backward()
            optimizer.step()
            print(f"[step {step}] SFT step done, sft_loss={sft_loss.item():.4f}")

    # logging
    if step % 20 == 0:
        print(f"step {step}: RL_loss={total_rl_loss.item():.4f}, buffer_ft_len={len(buffer_ft)}")

print("done (toy demo).")
