"""Recipes = data config + training config + threshold rule. Each named recipe overrides DEFAULT; `parent` chains overrides so
every rung of the ablation ladder differs from the previous one by the lever it names."""
import copy

DEFAULT = dict(
    data=dict(n_items=6000, data_seed=0, format_aug=True, weights="contrastive", n_replay=3000, gen_version=1),
    train=dict(method="full", freeze_layers=0, lora_r=16, lora_alpha=32, lr=2e-5, epochs=1, max_len=512, tokens_per_batch=8192,
               warmup=0.06, schedule="linear", label_smoothing=0.0, ema=0.0, swa_from=1.0, dropout=0.0, wd=0.01),
    threshold="fixed",
)

# maintainers' published optimiser settings (lr 5e-5, 2 epochs, cosine) applied to a data-only fix
MAINT = {"lr": 5e-5, "epochs": 2, "schedule": "cosine"}

RECIPES = {
    # data levers (maintainers' optimiser settings)
    "r0_naive": dict(data={"weights": "naive", "format_aug": False, "n_replay": 0}, train=MAINT),
    "r1_hardneg": dict(parent="r0_naive", data={"weights": "contrastive"}),
    "r2_format": dict(parent="r1_hardneg", data={"format_aug": True}),
    "r3_replay": dict(parent="r2_format", data={"n_replay": 3000}),
    # optimisation levers
    "r4_short": dict(parent="r3_replay", train={"lr": 2e-5, "epochs": 1, "schedule": "linear"}),
    "r5_freeze": dict(parent="r4_short", train={"freeze_layers": 11}),
    "r5_lora": dict(parent="r4_short", train={"method": "lora", "lr": 2e-4}),
    "r6_ema": dict(parent="r4_short", train={"ema": 0.98}),
    "r7_calib": dict(parent="r4_short", threshold="youden"),
    "r8_smooth": dict(parent="r4_short", train={"label_smoothing": 0.1}),
    # diversity lever: larger compositional negative pools (generator v2)
    "r9_diverse": dict(parent="r4_short", data={"gen_version": 2}),
    # framing lever: benign requests addressed to the agent in the positives' neutral framings (generator v3)
    "r10_framing": dict(parent="r9_diverse", data={"gen_version": 3}),
    # same diversity lever on the 2-epoch recipe, without replay (replay is what moved G4 under the bar and YAML recall down)
    "r11_diverse": dict(parent="r2_format", data={"gen_version": 2}),
    # framing lever on that same recipe
    "r12_framing": dict(parent="r2_format", data={"gen_version": 3}),
    # lighter replay, in case full replay overshoots
    "r13_replay1k": dict(parent="r2_format", data={"n_replay": 1000}),
    # stability levers on the passing data mix: the 2-epoch endpoint drifts across seeds once the loss is ~0
    "r14_oneepoch": dict(parent="r3_replay", train={"epochs": 1}),
    "r15_lowlr": dict(parent="r3_replay", train={"lr": 2e-5}),
    "r16_swa": dict(parent="r3_replay", train={"swa_from": 0.4}),
    # narrower average, closer to the endpoint, which had the smaller format gap
    "r20_swalate": dict(parent="r16_swa", train={"swa_from": 0.75}),
    "r17_freeze": dict(parent="r3_replay", train={"freeze_layers": 11}),
    "r18_smooth": dict(parent="r3_replay", train={"label_smoothing": 0.05}),
    "r19_dropout": dict(parent="r3_replay", train={"dropout": 0.1}),
    # one epoch at the maintainers' learning rate, on the v2 negative pools plus replay
    "r22_div1ep": dict(parent="r14_oneepoch", data={"gen_version": 2}),
    # larger batches: less noisy updates once most of the loss is gone
    "r21_batch": dict(parent="r3_replay", train={"tokens_per_batch": 16384}),
}


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if k == "parent":
            continue
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def resolve(name, recipes=None):
    recipes = recipes or RECIPES
    chain = []
    while name:
        chain.append(recipes[name])
        name = recipes[name].get("parent")
    cfg = copy.deepcopy(DEFAULT)
    for r in reversed(chain):
        cfg = merge(cfg, r)
    return cfg
