"""Einfache Oberfläche (Windows/Mac/Linux): Bilder wählen, Größe eingeben, Start."""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .cli import konvertiere


def main():
    root = tk.Tk()
    root.title("Stickdatei – Bild zu DST")
    root.geometry("620x460")
    dateien: list[str] = []

    frm = ttk.Frame(root, padding=14)
    frm.pack(fill="both", expand=True)
    ttk.Label(frm, text="Bilder (JPG, PNG, PDF, SVG, AI, EPS):", font=("Arial", 11, "bold")).grid(row=0, column=0, sticky="w")
    liste = tk.Listbox(frm, height=5)
    liste.grid(row=1, column=0, columnspan=3, sticky="we", pady=4)

    def waehlen():
        neu = filedialog.askopenfilenames(filetypes=[("Bilder", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.pdf *.svg *.ai *.eps"), ("Alle", "*.*")])
        for d in neu:
            if d not in dateien:
                dateien.append(d)
                liste.insert("end", d)

    ttk.Button(frm, text="Dateien wählen …", command=waehlen).grid(row=2, column=0, sticky="w")

    breite = tk.StringVar(value="100")
    farben = tk.StringVar(value="12")
    hg = tk.BooleanVar(value=False)
    ttk.Label(frm, text="Breite des Motivs in mm:").grid(row=3, column=0, sticky="w", pady=(12, 0))
    ttk.Entry(frm, textvariable=breite, width=8).grid(row=3, column=1, sticky="w", pady=(12, 0))
    ttk.Label(frm, text="Maximale Farben:").grid(row=4, column=0, sticky="w")
    ttk.Entry(frm, textvariable=farben, width=8).grid(row=4, column=1, sticky="w")
    ttk.Checkbutton(frm, text="Hintergrund mitsticken", variable=hg).grid(row=5, column=0, sticky="w")

    log = tk.Text(frm, height=9, wrap="word")
    log.grid(row=7, column=0, columnspan=3, sticky="nsew", pady=8)
    frm.rowconfigure(7, weight=1)
    frm.columnconfigure(2, weight=1)

    def schreib(t):
        root.after(0, lambda: (log.insert("end", t + "\n"), log.see("end")))

    def los():
        if not dateien:
            messagebox.showinfo("Stickdatei", "Bitte zuerst Bilder wählen.")
            return
        try:
            b = float(breite.get().replace(",", "."))
            f = int(farben.get())
        except ValueError:
            messagebox.showerror("Stickdatei", "Breite und Farben bitte als Zahl eingeben.")
            return

        def arbeit():
            for d in list(dateien):
                try:
                    out, _ = konvertiere(d, None, b, None, f, hintergrund_sticken=hg.get(), log=schreib)
                    schreib(f"OK → {out}")
                except Exception as ex:  # noqa: BLE001
                    schreib(f"FEHLER bei {d}: {ex}")
            schreib("Alles fertig.")

        threading.Thread(target=arbeit, daemon=True).start()

    ttk.Button(frm, text="Stickdateien erzeugen", command=los).grid(row=6, column=0, sticky="w", pady=6)
    root.mainloop()


if __name__ == "__main__":
    main()
