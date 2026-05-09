# =============================================================================
# Cell 1 — Environment Setup
# =============================================================================
import subprocess
r = subprocess.run(
    ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
    capture_output=True, text=True
)
print(r.stdout.strip() or 'ERROR: No GPU — switch runtime to T4')

import subprocess, sys, os

os.system('apt-get install -y swig -q')
os.system('pip install uv -q')
os.system("uv pip install --system 'stable-worldmodel[train,env]' -q")
os.system('git clone https://github.com/lucas-maes/le-wm /content/le-wm -q')
os.system('git clone https://github.com/galilai-group/stable-pretraining /content/stable-pretraining -q')
os.system('uv pip install --system -e /content/stable-pretraining -q')

sys.path.insert(0, '/content/stable-pretraining')
sys.path.insert(0, '/content/le-wm')
os.environ['STABLEWM_HOME'] = '/content/stablewm_data'
os.makedirs('/content/stablewm_data', exist_ok=True)

print('Setup complete.')

# =============================================================================
# Cell 2 — Download Weights & Load Model
# =============================================================================
import torch
from torch import nn
from huggingface_hub import snapshot_download
from module import ARPredictor, Embedder, MLP
from jepa import JEPA
from stable_pretraining.backbone.utils import vit_hf

os.makedirs('/content/stablewm_data/pusht', exist_ok=True)
snapshot_download(
    repo_id='quentinll/lewm-pusht',
    local_dir='/content/stablewm_data/pusht/lewm_hf'
)

model = JEPA(
    encoder=vit_hf(
        size='tiny', patch_size=14, image_size=224,
        pretrained=False, use_mask_token=False
    ),
    predictor=ARPredictor(
        num_frames=3, input_dim=192, hidden_dim=192, output_dim=192,
        depth=6, heads=16, mlp_dim=2048, dim_head=64,
        dropout=0.1, emb_dropout=0.0
    ),
    action_encoder=Embedder(input_dim=10, emb_dim=192),  # 10 = frame_skip(5) × action_dim(2)
    projector=MLP(input_dim=192, hidden_dim=2048, output_dim=192, norm_fn=nn.BatchNorm1d),
    pred_proj=MLP(input_dim=192, hidden_dim=2048, output_dim=192, norm_fn=nn.BatchNorm1d),
).to('cuda')

model.load_state_dict(
    torch.load('/content/stablewm_data/pusht/lewm_hf/weights.pt', map_location='cuda')
)
model.eval()
print(f'Model loaded — {sum(p.numel() for p in model.parameters()):,} parameters')

# =============================================================================
# Cell 3 — Experiment
# Tune these to explore different conditions:
# =============================================================================

# ── Hyperparameters ──────────────────────────────────────────────────────────
PERTURB_T  = 20   # timestep at which the perturbation occurs
TOTAL_T    = 50   # total trajectory length
FRAME_SKIP = 5    # gym steps per model step
SEED       = 42

# Color to swap TO at PERTURB_T (RGB). Try (255,0,0), (0,255,0), etc.
PERTURB_COLOR = (255, 150, 0)
# Starting color for the color experiment
BASE_COLOR    = (65, 105, 225)   # RoyalBlue
# ─────────────────────────────────────────────────────────────────────────────

import stable_worldmodel as swm
import numpy as np

world   = swm.World('swm/PushT-v1', num_envs=1, image_shape=(224, 224))
raw_env = world.envs.envs[0]
print('Env ready.')

# ── Helpers ──────────────────────────────────────────────────────────────────

def get_frame():
    """Grab the current rendered frame as a (1,1,3,224,224) CUDA tensor."""
    return (
        torch.tensor(raw_env.render())
            .permute(2, 0, 1).float()
            .unsqueeze(0).unsqueeze(0)
            .to('cuda') / 255.0
    )

def deterministic_action(t):
    angle     = t * 0.3
    magnitude = max(0.3, 1.0 - t * 0.01)
    return np.array([np.cos(angle) * magnitude, np.sin(angle) * magnitude], dtype=np.float32)

def step_env(action):
    """Run FRAME_SKIP gym steps; restart on done. Returns stacked actions."""
    stacked = []
    for _ in range(FRAME_SKIP):
        _, _, terminated, truncated, _ = raw_env.step(action)
        stacked.append(action)
        if terminated or truncated:
            raw_env.reset(seed=SEED)
    return stacked

def measure_surprise(perturb_fn=None):
    """
    Roll out a trajectory and return per-step prediction errors.

    perturb_fn: optional callable(t, env) called at the start of each timestep.
                Use it to teleport the agent, change color, etc.
    """
    raw_env.reset(seed=SEED)
    errors, prev_z, prev_act = [], None, None

    for t in range(TOTAL_T):
        if perturb_fn is not None:
            perturb_fn(t, raw_env.unwrapped)

        with torch.no_grad():
            z = model.encode({'pixels': get_frame()})['emb']

        if prev_z is not None:
            with torch.no_grad():
                z_hat = model.predict(prev_z, model.action_encoder(prev_act))
            errors.append(((z_hat - z) ** 2).mean().item())

        stacked  = step_env(deterministic_action(t))
        prev_z   = z
        prev_act = (
            torch.tensor(np.stack(stacked).flatten())
                .float().unsqueeze(0).unsqueeze(0).to('cuda')
        )

    return np.array(errors)

# ── Perturbation functions ────────────────────────────────────────────────────

def teleport(t, env):
    """Instantly move the agent to the opposite corner at PERTURB_T."""
    if t == PERTURB_T:
        current = np.array(env.agent.position)
        far     = np.array([450.0, 450.0]) if current.mean() < 256 else np.array([50.0, 50.0])
        env.agent.position = tuple(far)

def color_change(t, env):
    """Swap agent color at PERTURB_T; physics unaffected."""
    if t == 0:
        env.variation_space['agent']['color'].set_value(
            np.array(BASE_COLOR, dtype=np.uint8)
        )
    if t == PERTURB_T:
        env.variation_space['agent']['color'].set_value(
            np.array(PERTURB_COLOR, dtype=np.uint8)
        )

# ── Run ───────────────────────────────────────────────────────────────────────
print('Running baseline...')
baseline  = measure_surprise()
print('Running teleport (physics violation)...')
perturbed = measure_surprise(perturb_fn=teleport)
print('Running color change (appearance only)...')
color     = measure_surprise(perturb_fn=color_change)
print('Done.')

# =============================================================================
# Cell 4 — Plot
# =============================================================================
import matplotlib.pyplot as plt

ymin   = min(baseline.min(), perturbed.min(), color.min())
ymax   = max(baseline.max(), perturbed.max(), color.max())
yrange = ymax - ymin
ratio  = perturbed[PERTURB_T-1] / max(color[PERTURB_T-1], 1e-9)

fig, ax = plt.subplots(figsize=(14, 6))
fig.subplots_adjust(bottom=0.22)

ax.plot(baseline,  label='Normal physics', color='steelblue', linewidth=2)
ax.plot(color,     label='Agent color changed (appearance only)', color='seagreen', linewidth=1.5)
ax.plot(perturbed, label='Agent instantly moved (impossible in real physics)', color='crimson', linewidth=2)
ax.axvline(PERTURB_T - 1, color='gray', linestyle='--', label='Event occurs here')

ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9, frameon=True)

# Outside left
ax.annotate('No context yet —\nfirst prediction',
    xy=(0, perturbed[0]), xytext=(-12, perturbed[0] - 0.004),
    arrowprops=dict(arrowstyle='->', color='gray'), color='gray',
    fontsize=9, ha='right', annotation_clip=False)

# Mid-left pointing to spike
ax.annotate('Physics violation\ndetected here',
    xy=(PERTURB_T - 1, perturbed[PERTURB_T - 1]),
    xytext=(5, ymin + yrange * 0.6),
    arrowprops=dict(arrowstyle='->', color='crimson', lw=1.5),
    color='crimson', fontsize=9)

# Right of event pointing to green line near baseline
ax.annotate('Color change —\nmodel unaffected',
    xy=(PERTURB_T + 4, color[PERTURB_T + 3]),
    xytext=(PERTURB_T + 6, ymin + yrange * 0.55),
    arrowprops=dict(arrowstyle='->', color='seagreen', lw=1.5),
    color='seagreen', fontsize=9)

# Upper right, pointing to convergence
ax.annotate('Surprise fades as AI\nadjusts to new position',
    xy=(28, perturbed[27]),
    xytext=(28, ymin + yrange * 0.82),
    arrowprops=dict(arrowstyle='->', color='gray'),
    color='gray', fontsize=9, ha='center')

# Finding box upper left
ax.text(0.02, 0.97,
    f'Physics violation triggers {ratio:.1f}x more surprise\nthan a visual change alone.\n\n'
    'The AI learned to track physics, not appearance —\nwithout being told to.',
    transform=ax.transAxes, ha='left', va='top', fontsize=9,
    bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', edgecolor='gray', alpha=0.9))

ax.set_xlabel('Time')
ax.set_yticks([ymin, ymax])
ax.set_yticklabels(['Low surprise', 'High surprise'])
ax.set_title(
    'Physics vs Appearance: What did the AI actually learn?\n'
    'Model trained only on pixel sequences — no physics rules, no labels'
)
plt.show()

# ── Numeric summary ───────────────────────────────────────────────────────────
print(f'\n{"Step":<6} {"Baseline":<14} {"Teleport":<14} {"Color":<14} {"Teleport > Color?"}')
for i in range(PERTURB_T - 3, PERTURB_T + 6):
    flag = "✓" if perturbed[i] > color[i] else "✗"
    print(f'{i:<6} {baseline[i]:.5f}        {perturbed[i]:.5f}        {color[i]:.5f}        {flag}')

import torch, numpy as np, matplotlib.pyplot as plt

def measure_straightness(perturb_fn=None):
    raw_env.reset(seed=SEED)
    embeddings = []

    for t in range(TOTAL_T):
        if perturb_fn is not None:
            perturb_fn(t, raw_env.unwrapped)

        with torch.no_grad():
            z = model.encode({'pixels': get_frame()})['emb']
        embeddings.append(z.squeeze().cpu().numpy())
        step_env(deterministic_action(t))

    embeddings = np.stack(embeddings)
    velocities = np.diff(embeddings, axis=0)

    cosines = []
    for i in range(len(velocities) - 1):
        v1 = velocities[i]
        v2 = velocities[i + 1]
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        cosines.append(cos)

    return np.array(cosines)

print('Measuring baseline...')
straight_baseline  = measure_straightness()
print('Measuring teleport...')
straight_perturbed = measure_straightness(perturb_fn=teleport)
print('Done.')

drop         = straight_perturbed[PERTURB_T - 2]
base_mean    = straight_baseline.mean()
perturb_mean = straight_perturbed.mean()

print(f'Baseline mean : {base_mean:.4f}')
print(f'Teleport mean : {perturb_mean:.4f}')
print(f'Drop at event : {drop:.4f}')

fig, ax = plt.subplots(figsize=(14, 7))
fig.subplots_adjust(bottom=0.22, left=0.18)

ax.axhline(0, color='lightgray', linewidth=1, zorder=0)
ax.plot(straight_baseline,  label='Normal physics', color='steelblue', linewidth=2)
ax.plot(straight_perturbed, label='Agent instantly moved (impossible in real physics)', color='crimson', linewidth=2)
ax.axvline(PERTURB_T - 2, color='gray', linestyle='--', label='Event occurs here')

ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=9, frameon=True)

# Zone 1: outside left
ax.annotate('Measuring direction\nconsistency in the\nAI\'s internal space',
    xy=(0, straight_baseline[0]),
    xytext=(-16, 0),
    arrowprops=dict(arrowstyle='->', color='gray'),
    color='gray', fontsize=9,
    ha='right', annotation_clip=False)

# Zone 2: center-left, text above zero line
ax.annotate('Both lines near zero\nbefore the event',
    xy=(8, 0.0),
    xytext=(5, 0.45),
    arrowprops=dict(arrowstyle='->', color='gray'),
    color='gray', fontsize=9, ha='center')

# Zone 3: right of drop
ax.annotate('Physics violation —\nsharp reversal in\nAI\'s internal space',
    xy=(PERTURB_T - 2, drop),
    xytext=(PERTURB_T + 5, drop + 0.05),
    arrowprops=dict(arrowstyle='->', color='crimson', lw=1.5),
    color='crimson', fontsize=9)

# Zone 4: upper center-right
ax.annotate('Returns to near-zero —\nviolation absorbed',
    xy=(25, straight_perturbed[24]),
    xytext=(25, 0.7),
    arrowprops=dict(arrowstyle='->', color='gray'),
    color='gray', fontsize=9, ha='center')

# Zone 5: finding box — bottom right
ax.text(0.98, 0.08,
    f'Violation detectable (drop to {drop:.2f}).\n'
    f'Smoothness claim not confirmed\n'
    f'(baseline avg: {base_mean:.2f}, near zero).',
    transform=ax.transAxes, ha='right', va='bottom', fontsize=9,
    bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow',
              edgecolor='gray', alpha=0.9))

ax.set_xlabel('Time')
ax.set_ylim(-1.1, 1.1)
ax.set_yticks([-1.0, 0.0, 1.0])
ax.set_yticklabels(['← Reversed direction', 'No consistency', 'Perfectly straight →'])
ax.set_title(
    'Does the AI move smoothly through its own mental space?\n'
    'Testing whether the model builds a coherent internal picture of the world over time'
)
plt.show()
