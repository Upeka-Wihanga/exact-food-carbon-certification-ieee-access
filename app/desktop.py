"""Desktop workflow for comparing two recipes and recording exact disclosures."""

import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from .service import MODEL_MODES, SAMPLE, SCORERS, Session, read_case


BACKGROUND = "#eef3ee"
INK = "#182c22"
SUBTLE = "#496258"


class Desktop:
    def __init__(self, root, path, record, prior, scorer):
        self.root = root
        self.path, self.record = path, record
        root.title("Food Carbon Certification")
        root.geometry("865x680")
        root.minsize(720, 630)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), foreground=INK, background=BACKGROUND)
        style.configure("TFrame", background=BACKGROUND)
        style.configure("TLabel", background=BACKGROUND)
        style.configure("Title.TLabel", font=("Segoe UI", 26, "bold"))
        style.configure("Result.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Secondary.TLabel", foreground=SUBTLE)
        style.configure("Action.TButton", padding=(12, 8), background="#236145", foreground="white")
        style.map("Action.TButton", background=[("active", "#1a5139"), ("disabled", "#d5dfd8")],
                  foreground=[("disabled", "#52645b")])
        style.configure("TButton", padding=(9, 6))
        root.configure(background=BACKGROUND)
        body = ttk.Frame(root, padding=(30, 20))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(8, weight=1)
        ttk.Label(body, text="Food carbon certification", style="Title.TLabel").grid(row=0, sticky="w")
        ttk.Label(body, text="Upstream ingredient emissions under the supplied uncertainty intervals",
                  style="Secondary.TLabel").grid(row=1, sticky="w", pady=(2, 12))
        bar = ttk.Frame(body)
        bar.grid(row=2, sticky="ew")
        ttk.Button(bar, text="Open recipe pair", command=self.open_case).pack(side="left")
        ttk.Button(bar, text="Load example", command=self.load_example).pack(side="left", padx=6)
        self.prior = tk.StringVar(value=prior)
        self.scorer = tk.StringVar(value=scorer)
        for label, value, options in (("Prior", self.prior, MODEL_MODES), ("Scorer", self.scorer, tuple(SCORERS))):
            ttk.Label(bar, text=label).pack(side="left", padx=(13, 5))
            choice = ttk.Combobox(bar, textvariable=value, values=options, width=10, state="readonly")
            choice.pack(side="left")
            choice.bind("<<ComboboxSelected>>", self.reset)
        ttk.Button(bar, text="Reset", command=self.reset).pack(side="right")
        self.foods, self.status, self.bounds = (tk.StringVar() for _ in range(3))
        ttk.Label(body, textvariable=self.foods, style="Secondary.TLabel").grid(row=3, sticky="w", pady=(15, 2))
        ttk.Label(body, textvariable=self.status, style="Result.TLabel").grid(row=4, sticky="w")
        ttk.Label(body, textvariable=self.bounds, wraplength=630).grid(row=5, sticky="w", pady=(2, 10))
        self.query = tk.StringVar()
        ttk.Label(body, textvariable=self.query, wraplength=630).grid(row=6, sticky="w")
        line = ttk.Frame(body)
        line.grid(row=7, sticky="ew", pady=(6, 10))
        self.answer = ttk.Entry(line, width=18)
        self.answer.pack(side="left")
        self.answer.bind("<Return>", self.apply)
        self.submit = ttk.Button(line, text="Record observation", command=self.apply, style="Action.TButton")
        self.submit.pack(side="left", padx=6)
        self.example = ttk.Button(line, text="Use example answer", command=self.example_answer)
        self.example.pack(side="left")
        self.details = tk.Text(body, height=7, wrap="word", font=("Segoe UI", 10), background="#ffffff",
                               foreground=INK, padx=12, pady=9, relief="flat")
        self.details.grid(row=8, sticky="nsew")
        footer = ttk.Frame(body)
        footer.grid(row=9, sticky="ew", pady=(8, 0))
        self.error = tk.StringVar()
        ttk.Label(footer, textvariable=self.error, foreground="#8b3030", wraplength=495).pack(side="left")
        ttk.Button(footer, text="Save evidence", command=self.save).pack(side="right")
        self.reset()

    def replace_case(self, path, record):
        session = Session(record, self.prior.get(), self.scorer.get())
        self.path, self.record, self.session = path, record, session
        self.refresh()

    def reset(self, _event=None):
        self.replace_case(self.path, self.record)

    def open_case(self):
        path = filedialog.askopenfilename(filetypes=[("Recipe pair JSON", "*.json")], parent=self.root)
        if path:
            try:
                self.replace_case(Path(path), read_case(path))
            except (ValueError, OSError) as exc:
                self.error.set(str(exc))

    def load_example(self):
        self.replace_case(SAMPLE, read_case(SAMPLE))

    def refresh(self):
        snapshot = self.session.snapshot()
        a, b = snapshot["foods"]
        self.foods.set(f"A  {a}     •     B  {b}")
        labels = {"A_LOWER": f"Certified  •  {a} is lower", "B_LOWER": f"Certified  •  {b} is lower"}
        self.status.set(labels.get(snapshot["decision"], "Abstain  •  Strict ranking unresolved"))
        lo, hi = snapshot["difference_bounds"]
        self.bounds.set(f"A − B  [{lo:.6g}, {hi:.6g}] kg CO₂e / kg  •  "
                        f"{snapshot['spent']} of {snapshot['budget']} queries used")
        action = snapshot["next_query"]
        detail = snapshot["query_details"]
        if detail:
            lo, hi = detail["interval"]
            self.query.set(f"{detail['prompt']}. Enter [{lo:.6g}, {hi:.6g}] {detail['unit']}.")
        else:
            self.query.set(snapshot["reason"])
        self.answer.configure(state="normal")
        self.answer.delete(0, "end")
        self.answer.configure(state="normal" if action else "disabled")
        self.submit.configure(state="normal" if action else "disabled")
        sample = self.record.get("demo_observations", {})
        can_demo = isinstance(sample, dict) and action in sample
        self.example.configure(state="normal" if can_demo else "disabled")
        weights = snapshot["lower_half_weights"]
        work = snapshot["first_query_work"]
        history = "\n".join(f"{row['query']}  =  {row['answer']:.6g}" for row in snapshot["observations"])
        content = (f"Lower-half share probabilities  A {weights[0]:.1%}  •  B {weights[1]:.1%}\n"
                   f"First-query integrations {work['integrated']}  •  "
                   f"Constant scores {work['constant']}  •  Pruned scores {work['pruned']}\n\n"
                   f"Recorded observations\n{history or 'No observations recorded.'}")
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", content)
        self.details.configure(state="disabled")
        self.error.set("")

    def example_answer(self):
        code = self.session.snapshot()["next_query"]
        self.answer.delete(0, "end")
        self.answer.insert(0, str(self.record["demo_observations"][code]))
        self.apply()

    def apply(self, _event=None):
        try:
            if query := self.session.snapshot()["next_query"]:
                self.session.observe(query, self.answer.get())
                self.refresh()
        except ValueError as exc:
            self.error.set(str(exc))

    def save(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", parent=self.root)
        if path:
            try:
                payload = self.session.export_evidence()
                Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            except OSError as exc:
                self.error.set(str(exc))


def launch(path, record, prior, scorer):
    root = tk.Tk()
    Desktop(root, path, record, prior, scorer)
    root.mainloop()
