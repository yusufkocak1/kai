import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

PAIRS = [
    ("selam", "aleykümselam"),
    ("merhaba", "merhaba, hoş geldin"),
    ("nasılsın", "iyiyim, sen?"),
    ("günaydın", "günaydın!"),
    ("iyi geceler", "sana da iyi geceler"),
]
SEP, END, PAD = ">", "\n", "_"

BLOCK_SIZE = 12
EMBED_DIM = 6
HIDDEN_DIM = 48
STEPS = 800
LEARNING_RATE = 0.003
DRAW_EVERY = 10

samples = [q + SEP + a + END for q, a in PAIRS]
vocab = sorted(set("".join(samples)) | {PAD})
stoi = {c: i for i, c in enumerate(vocab)}
itos = {i: c for c, i in stoi.items()}
VOCAB_SIZE = len(vocab)


def show_char(c):
    return {"\n": "⏎", " ": "␣", PAD: "·"}.get(c, c)


def encode(text):
    return [stoi[c] for c in text if c in stoi]


def build_dataset():
    xs, ys = [], []
    for s in samples:
        context = [stoi[PAD]] * BLOCK_SIZE
        for idx in encode(s):
            xs.append(context)
            ys.append(idx)
            context = context[1:] + [idx]
    return np.array(xs), np.array(ys)


class TinyLM:
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        fan_in = BLOCK_SIZE * EMBED_DIM
        self.params = {
            "C": rng.normal(0, 1, (VOCAB_SIZE, EMBED_DIM)),
            "W1": rng.normal(0, 1 / np.sqrt(fan_in), (fan_in, HIDDEN_DIM)),
            "b1": np.zeros(HIDDEN_DIM),
            "W2": rng.normal(0, 0.1, (HIDDEN_DIM, VOCAB_SIZE)),
            "b2": np.zeros(VOCAB_SIZE),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def forward(self, x):
        p = self.params
        emb = p["C"][x].reshape(len(x), -1)
        hidden = np.tanh(emb @ p["W1"] + p["b1"])
        logits = hidden @ p["W2"] + p["b2"]
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        return emb, hidden, probs

    def train_step(self, x, y):
        p = self.params
        n = len(x)
        emb, hidden, probs = self.forward(x)
        loss = -np.log(probs[np.arange(n), y] + 1e-9).mean()

        d_logits = probs.copy()
        d_logits[np.arange(n), y] -= 1
        d_logits /= n
        grads = {
            "W2": hidden.T @ d_logits,
            "b2": d_logits.sum(0),
        }
        d_pre = (d_logits @ p["W2"].T) * (1 - hidden**2)
        grads["W1"] = emb.T @ d_pre
        grads["b1"] = d_pre.sum(0)
        d_emb = (d_pre @ p["W1"].T).reshape(n, BLOCK_SIZE, EMBED_DIM)
        grads["C"] = np.zeros_like(p["C"])
        np.add.at(grads["C"], x, d_emb)

        self.t += 1
        b1, b2 = 0.9, 0.999
        for k in p:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - b1**self.t)
            v_hat = self.v[k] / (1 - b2**self.t)
            p[k] -= LEARNING_RATE * m_hat / (np.sqrt(v_hat) + 1e-8)
        return loss

    def generate(self, prompt, max_len=30, on_step=None):
        context = ([stoi[PAD]] * BLOCK_SIZE + encode(prompt + SEP))[-BLOCK_SIZE:]
        out = ""
        for _ in range(max_len):
            emb, hidden, probs = self.forward(np.array([context]))
            idx = int(probs[0].argmax())
            if on_step:
                on_step(context, emb[0], hidden[0], probs[0], idx, out)
            if itos[idx] == END:
                break
            out += itos[idx]
            context = context[1:] + [idx]
        return out


class NetworkView:
    def __init__(self, model):
        self.model = model
        plt.ion()
        self.fig = plt.figure(figsize=(15, 8))
        grid = self.fig.add_gridspec(2, 2, width_ratios=[2.2, 1], hspace=0.4)
        self.ax_net = self.fig.add_subplot(grid[:, 0])
        self.ax_loss = self.fig.add_subplot(grid[0, 1])
        self.ax_prob = self.fig.add_subplot(grid[1, 1])

        n_in = BLOCK_SIZE * EMBED_DIM
        self.pos_in = np.c_[np.zeros(n_in), np.linspace(1, 0, n_in)]
        self.pos_hid = np.c_[np.ones(HIDDEN_DIM), np.linspace(0.95, 0.05, HIDDEN_DIM)]
        self.pos_out = np.c_[np.full(VOCAB_SIZE, 2.0), np.linspace(0.98, 0.02, VOCAB_SIZE)]

        segs1 = [[a, b] for a in self.pos_in for b in self.pos_hid]
        segs2 = [[a, b] for a in self.pos_hid for b in self.pos_out]
        self.lines1 = LineCollection(segs1, linewidths=0.5, zorder=1)
        self.lines2 = LineCollection(segs2, linewidths=0.5, zorder=1)
        self.ax_net.add_collection(self.lines1)
        self.ax_net.add_collection(self.lines2)

        kw = dict(cmap="coolwarm", vmin=-1, vmax=1, edgecolors="k", linewidths=0.4, zorder=2)
        self.dots_in = self.ax_net.scatter(*self.pos_in.T, c=np.zeros(len(self.pos_in)), s=30, **kw)
        self.dots_hid = self.ax_net.scatter(*self.pos_hid.T, c=np.zeros(HIDDEN_DIM), s=45, **kw)
        self.dots_out = self.ax_net.scatter(*self.pos_out.T, c=np.zeros(VOCAB_SIZE), s=60, cmap="Greens", vmin=0, vmax=1,
                                            edgecolors="k", linewidths=0.4, zorder=2)

        self.context_labels = []
        for i in range(BLOCK_SIZE):
            y = self.pos_in[i * EMBED_DIM:(i + 1) * EMBED_DIM, 1].mean()
            self.context_labels.append(self.ax_net.text(-0.08, y, "", ha="right", va="center",
                                                        fontsize=13, family="monospace"))
        self.out_labels = [self.ax_net.text(2.05, y, show_char(itos[i]), va="center", fontsize=9,
                                            family="monospace")
                           for i, (_, y) in enumerate(self.pos_out)]
        for x, name in [(0, f"Girdi\n({BLOCK_SIZE} karakter x {EMBED_DIM} sayı)"), (1, f"Gizli katman\n({HIDDEN_DIM} nöron, tanh)"),
                        (2, "Çıktı\n(sonraki karakter olasılığı)")]:
            self.ax_net.text(x, 1.04, name, ha="center", fontsize=10, weight="bold")
        self.ax_net.set_xlim(-0.35, 2.25)
        self.ax_net.set_ylim(-0.03, 1.12)
        self.ax_net.axis("off")

        self.bars = self.ax_prob.bar(range(VOCAB_SIZE), np.zeros(VOCAB_SIZE), color="tab:green")
        self.ax_prob.set_xticks(range(VOCAB_SIZE), [show_char(c) for c in vocab], fontsize=8)
        self.ax_prob.set_ylim(0, 1)
        self.ax_prob.set_title("Sonraki karakter için olasılıklar")

        self.loss_history = []
        (self.loss_line,) = self.ax_loss.plot([], [])
        self.ax_loss.set_title("Loss (hata) — düştükçe model öğreniyor")
        self.ax_loss.set_xlabel("adım")
        self.ax_loss.set_yscale("log")
        self.update_weights()

    def update_weights(self):
        p = self.model.params
        for lines, w in [(self.lines1, p["W1"]), (self.lines2, p["W2"])]:
            flat = w.ravel()
            strength = np.abs(flat) / (np.abs(flat).max() + 1e-9)
            colors = np.zeros((len(flat), 4))
            colors[:, 0] = flat > 0
            colors[:, 2] = flat <= 0
            colors[:, 3] = strength**3 * 0.6
            lines.set_color(colors)

    def show_activations(self, context, emb, hidden, probs, chosen):
        self.dots_in.set_array(np.tanh(emb))
        self.dots_hid.set_array(hidden)
        self.dots_out.set_array(probs)
        self.dots_out.set_sizes(30 + 400 * probs)
        for label, idx in zip(self.context_labels, context):
            label.set_text(show_char(itos[idx]))
        for i, label in enumerate(self.out_labels):
            label.set_weight("bold" if i == chosen else "normal")
            label.set_color("red" if i == chosen else "black")
        for i, bar in enumerate(self.bars):
            bar.set_height(probs[i])
            bar.set_color("red" if i == chosen else "tab:green")

    def update_loss(self, loss):
        self.loss_history.append(loss)
        self.loss_line.set_data(range(len(self.loss_history)), self.loss_history)
        self.ax_loss.relim()
        self.ax_loss.autoscale_view()

    def set_title(self, text):
        self.fig.suptitle(text, fontsize=14, family="monospace")

    def refresh(self, pause=0.001):
        plt.pause(pause)


def train(model, view):
    x, y = build_dataset()
    print(f"Sözlük ({VOCAB_SIZE} karakter): {''.join(show_char(c) for c in vocab)}")
    print(f"Eğitim örneği sayısı: {len(x)}")
    probe_prompt = "selam"
    for step in range(1, STEPS + 1):
        loss = model.train_step(x, y)
        view.update_loss(loss)
        if step % DRAW_EVERY == 0 or step == 1:
            reply = model.generate(probe_prompt)
            context = ([stoi[PAD]] * BLOCK_SIZE + encode(probe_prompt + SEP))[-BLOCK_SIZE:]
            emb, hidden, probs = model.forward(np.array([context]))
            view.update_weights()
            view.show_activations(context, emb[0], hidden[0], probs[0], int(probs[0].argmax()))
            view.set_title(f"Eğitim adım {step}/{STEPS}  loss={loss:.3f}\n'{probe_prompt}' → '{reply}'")
            view.refresh()
            print(f"adım {step:5d}  loss {loss:.4f}  selam → {reply!r}")


def chat(model, view):
    print("\nEğitim bitti! Bir şey yaz (çıkmak için boş bırak + Enter).")
    while True:
        prompt = input("Sen: ").strip().lower()
        if not prompt:
            break

        def on_step(context, emb, hidden, probs, chosen, so_far):
            view.show_activations(context, emb, hidden, probs, chosen)
            view.set_title(f"Sen: {prompt}\nModel: {so_far}{show_char(itos[chosen])}")
            view.refresh(0.4)

        reply = model.generate(prompt, on_step=on_step)
        print(f"Model: {reply}")


def main():
    model = TinyLM()
    view = NetworkView(model)
    train(model, view)
    if "--no-chat" not in sys.argv:
        chat(model, view)


if __name__ == "__main__":
    main()
