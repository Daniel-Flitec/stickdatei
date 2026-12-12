"""Einfache Oberfläche (Windows/Mac/Linux): Bilder wählen, Größe eingeben, Start."""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .cli import konvertiere, motiv_masse, zielgroesse, text_zu_bild, text_hinweise
from . import stoffe as S
from . import design as DS


def _kopf(root):
    """Kopfband im Stickdatei-Design: Nachtblau, Kupfer-Zickzack, Name."""
    c = tk.Canvas(root, height=64, bg=DS.NACHTBLAU, highlightthickness=0)
    c.pack(fill="x")
    c.create_line(18, 36, 74, 36, fill=DS.WEISS, width=2)
    pts = []
    for x, y in DS.logo_punkte(22, 22, 48, 26, 4):
        pts += [x, 22 + 26 - (y - 22)]
    c.create_line(*pts, fill=DS.KUPFER, width=4, joinstyle="round", capstyle="round")
    c.create_text(90, 24, text=DS.NAME.upper(), anchor="w", fill=DS.WEISS, font=("Arial", 16, "bold"))
    c.create_text(90, 46, text=DS.UNTERTITEL, anchor="w", fill="#C9D0E0", font=("Arial", 10))
    tk.Frame(root, height=3, bg=DS.KUPFER).pack(fill="x")


def main():
    root = tk.Tk()
    root.title(f"{DS.NAME} – {DS.UNTERTITEL}")
    root.geometry("860x760")
    _kopf(root)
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

    farben = tk.StringVar(value="12")
    hg = tk.BooleanVar(value=False)
    exp = tk.BooleanVar(value=False)
    stofffarbe = tk.StringVar(value="")
    ttk.Label(frm, text="Die Endgröße wird für jedes Bild einzeln abgefragt.").grid(row=3, column=0, columnspan=2, sticky="w", pady=(12, 0))
    ttk.Label(frm, text="Maximale Farben:").grid(row=4, column=0, sticky="w")
    ttk.Entry(frm, textvariable=farben, width=8).grid(row=4, column=1, sticky="w")
    ttk.Checkbutton(frm, text="Hintergrund mitsticken", variable=hg).grid(row=5, column=0, sticky="w")
    ttk.Checkbutton(frm, text="Zusätzlich EXP + INF für BERNINA", variable=exp).grid(row=6, column=2, sticky="w")
    ttk.Label(frm, text="Stofffarbe (optional, z. B. schwarz, anthrazit, #303030):").grid(row=2, column=2, sticky="w")
    ttk.Entry(frm, textvariable=stofffarbe, width=20).grid(row=3, column=2, sticky="w")
    stoff_namen = [f"{st.name} ({st.beispiele})" for st in S.STOFFE.values()]
    stoff_var = tk.StringVar(value="")
    ttk.Label(frm, text="Stoffart (Pflicht):").grid(row=4, column=2, sticky="w")
    ttk.Combobox(frm, textvariable=stoff_var, values=stoff_namen, state="readonly", width=38).grid(row=5, column=2, sticky="w")

    log = tk.Text(frm, height=9, wrap="word")
    log.grid(row=7, column=0, columnspan=3, sticky="nsew", pady=8)
    frm.rowconfigure(7, weight=1)
    frm.columnconfigure(2, weight=1)

    def schreib(t):
        root.after(0, lambda: (log.insert("end", t + "\n"), log.see("end")))

    def groesse_fragen(datei, motiv_ratio):
        """Dialog: Breite oder Höhe in mm, andere Seite wird live angezeigt."""
        dlg = tk.Toplevel(root)
        dlg.title("Endgröße der Stickdatei")
        dlg.transient(root)
        dlg.grab_set()
        f = ttk.Frame(dlg, padding=14)
        f.pack(fill="both", expand=True)
        import os
        ttk.Label(f, text=os.path.basename(datei), font=("Arial", 11, "bold")).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(f, text="In welcher Größe soll die fertige Stickdatei sein?").grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 8))
        seite = tk.StringVar(value="breite")
        wert = tk.StringVar()
        info = tk.StringVar(value="Proportionen bleiben erhalten.")
        ttk.Radiobutton(f, text="Breite", variable=seite, value="breite").grid(row=2, column=0, sticky="w")
        ttk.Radiobutton(f, text="Höhe", variable=seite, value="hoehe").grid(row=2, column=1, sticky="w")
        e = ttk.Entry(f, textvariable=wert, width=10)
        e.grid(row=3, column=0, sticky="w", pady=6)
        ttk.Label(f, text="mm").grid(row=3, column=1, sticky="w")
        ttk.Label(f, textvariable=info).grid(row=4, column=0, columnspan=3, sticky="w")
        ergebnis = {}

        def aktualisieren(*_):
            try:
                v = float(wert.get().replace(",", "."))
                b, h = zielgroesse(motiv_ratio, v if seite.get() == "breite" else None,
                                   v if seite.get() == "hoehe" else None)
                info.set(f"Fertige Stickdatei: {b:.1f} × {h:.1f} mm (B × H)")
                return b, h
            except (ValueError, ZeroDivisionError):
                info.set("Bitte eine Zahl in mm eingeben.")
                return None

        wert.trace_add("write", aktualisieren)
        seite.trace_add("write", aktualisieren)

        def ok(*_):
            r = aktualisieren()
            if r and r[0] > 0 and r[1] > 0:
                ergebnis["bh"] = r
                dlg.destroy()

        ttk.Button(f, text="Übernehmen", command=ok).grid(row=5, column=0, pady=(10, 0), sticky="w")
        ttk.Button(f, text="Bild überspringen", command=dlg.destroy).grid(row=5, column=1, pady=(10, 0), sticky="w")
        e.bind("<Return>", ok)
        e.focus_set()
        root.wait_window(dlg)
        return ergebnis.get("bh")

    def los():
        if not dateien:
            messagebox.showinfo("Stickdatei", "Bitte zuerst Bilder wählen.")
            return
        try:
            f = int(farben.get())
        except ValueError:
            messagebox.showerror("Stickdatei", "Farben bitte als Zahl eingeben.")
            return
        if not stoff_var.get():
            messagebox.showinfo("Stickdatei", "Bitte zuerst die Stoffart wählen. Dichte, Zugausgleich, Unterlage und Vlies richten sich danach.")
            return
        stoff = list(S.STOFFE.values())[stoff_namen.index(stoff_var.get())]
        auftraege = []
        for d in list(dateien):
            try:
                _, _, mr = motiv_masse(d, hg.get())
            except Exception as ex:  # noqa: BLE001
                schreib(f"FEHLER bei {d}: {ex}")
                continue
            bh = groesse_fragen(d, mr)
            if bh is None:
                schreib(f"Übersprungen: {d}")
                continue
            auftraege.append((d, bh[0]))

        def arbeit():
            for d, b in auftraege:
                try:
                    out, _ = konvertiere(d, None, b, None, f, hintergrund_sticken=hg.get(), log=schreib, stoff=stoff, bernina_exp=exp.get(), stofffarbe=stofffarbe.get().strip() or None)
                    schreib(f"OK → {out}")
                except Exception as ex:  # noqa: BLE001
                    schreib(f"FEHLER bei {d}: {ex}")
            schreib("Alles fertig.")

        threading.Thread(target=arbeit, daemon=True).start()

    ttk.Button(frm, text="Stickdateien erzeugen", command=los).grid(row=6, column=0, sticky="w", pady=6)

    # ---- Text sticken ----
    from .text import SCHRIFTEN, schriftmuster
    import os, sys, tempfile
    text_var = tk.StringVar()
    schrift_var = tk.StringVar()
    farbe_var = tk.StringVar(value="1800")
    tf = ttk.LabelFrame(frm, text="Text sticken", padding=8)
    tf.grid(row=8, column=0, columnspan=3, sticky="we")
    ttk.Label(tf, text="Text (neue Zeile mit \\n):").grid(row=0, column=0, sticky="w")
    ttk.Entry(tf, textvariable=text_var, width=40).grid(row=0, column=1, columnspan=2, sticky="w")
    schrift_namen = [f"{i + 1}. {sc.name} – {sc.stil}" for i, sc in enumerate(SCHRIFTEN.values())]
    ttk.Label(tf, text="Schrift:").grid(row=1, column=0, sticky="w")
    ttk.Combobox(tf, textvariable=schrift_var, values=schrift_namen, state="readonly", width=42).grid(row=1, column=1, sticky="w")
    ttk.Label(tf, text="Madeira-Nr. oder #RRGGBB:").grid(row=2, column=0, sticky="w")
    ttk.Entry(tf, textvariable=farbe_var, width=10).grid(row=2, column=1, sticky="w")

    def muster_zeigen():
        t = text_var.get().strip() or "Beispieltext"
        pfad = os.path.join(tempfile.gettempdir(), "stickdatei_schriftmuster.png")
        schriftmuster(t, pfad)
        if sys.platform.startswith("win"):
            os.startfile(pfad)  # noqa
        else:
            import subprocess
            subprocess.Popen(["xdg-open" if sys.platform.startswith("linux") else "open", pfad])
        schreib(f"Schriftmuster: {pfad}")

    def text_los():
        t = text_var.get().strip()
        if not t or not schrift_var.get() or not stoff_var.get():
            messagebox.showinfo("Stickdatei", "Bitte Text, Schrift und Stoffart wählen.")
            return
        schrift_key = list(SCHRIFTEN)[schrift_namen.index(schrift_var.get())]
        ziel = filedialog.askdirectory(title="Ausgabeordner für den Text")
        if not ziel:
            return
        try:
            png = text_zu_bild(t, schrift_key, farbe_var.get(), ziel)
            _, _, mr = motiv_masse(png)
        except Exception as ex:  # noqa: BLE001
            messagebox.showerror("Stickdatei", str(ex))
            return
        bh = groesse_fragen(png, mr)
        if not bh:
            return
        stoff = list(S.STOFFE.values())[stoff_namen.index(stoff_var.get())]
        hinw = text_hinweise(t, schrift_key, bh[0], None, png, stoff)
        for x in hinw:
            if x.startswith("Achtung: Kleinbuchstaben") and not messagebox.askyesno("Stickdatei", x + "\n\nTrotzdem in dieser Größe erzeugen?"):
                return

        def arbeit():
            try:
                out, _ = konvertiere(png, ziel, bh[0], None, int(farben.get()), log=schreib, stoff=stoff,
                                     bernina_exp=exp.get(), stofffarbe=stofffarbe.get().strip() or None,
                                     scharf=True, extra_hinweise=hinw)
                schreib(f"OK → {out}")
            except Exception as ex:  # noqa: BLE001
                schreib(f"FEHLER: {ex}")

        threading.Thread(target=arbeit, daemon=True).start()

    ttk.Button(tf, text="Schriftmuster zeigen", command=muster_zeigen).grid(row=3, column=0, sticky="w", pady=4)
    ttk.Button(tf, text="Text sticken", command=text_los).grid(row=3, column=1, sticky="w", pady=4)
    root.mainloop()


if __name__ == "__main__":
    main()
