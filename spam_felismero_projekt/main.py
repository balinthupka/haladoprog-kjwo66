from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


def szoveg_tisztitas(szoveg):
    tiszta = szoveg.strip().lower()

    ekezetek = {
        "á": "a", "é": "e", "í": "i", "ó": "o", "ö": "o",
        "ő": "o", "ú": "u", "ü": "u", "ű": "u"
    }
    for ekezetes, sima in ekezetek.items():
        tiszta = tiszta.replace(ekezetes, sima)

    irasjelek = ".,!?;:()[]\"'-"
    for jel in irasjelek:
        tiszta = tiszta.replace(jel, " ")

    szavak = tiszta.split()
    return " ".join(szavak)


def adatbeolvasas(fajlnev):
    adatok = []

    try:
        with open(fajlnev, "r", encoding="utf-8") as f:
            sorok = f.readlines()
    except FileNotFoundError:
        print(f"[Hiba] A(z) '{fajlnev}' fájl nem található!")
        return adatok
    except IOError as e:
        print(f"[Hiba] Fájlolvasási hiba történt: {e}")
        return adatok

    for sorszam, sor in enumerate(sorok[1:], start=2):
        sor = sor.strip()

        if sor == "":
            print(f"[Hiba] A(z) {sorszam}. sor üres. Kihagyás...")
            continue

        try:
            reszek = sor.split(";", 1)
            if len(reszek) != 2:
                raise ValueError("Hiányzó elválasztójel (;)")

            kategoria = reszek[0].strip().lower()
            uzenet = reszek[1].strip()

            if kategoria not in ["spam", "ham"]:
                raise ValueError(f"Ismeretlen kategória: '{kategoria}'")

            if uzenet == "":
                raise ValueError("Üres üzenetszöveg")

            adatok.append({
                "kategoria": kategoria,
                "eredeti_uzenet": uzenet,
                "tiszta_uzenet": szoveg_tisztitas(uzenet)
            })

        except ValueError as e:
            print(f"[Hiba] A(z) {sorszam}. sor hibás adatot tartalmaz ({e}). Kihagyás...")

    print(f"[Siker] Összesen {len(adatok)} érvényes üzenet beolvasva.")
    return adatok


def statisztika_keszites(adatok):
    spam_uzenetek = [a["tiszta_uzenet"] for a in adatok if a["kategoria"] == "spam"]
    ham_uzenetek = [a["tiszta_uzenet"] for a in adatok if a["kategoria"] == "ham"]

    spam_szavak = {}
    for uzenet in spam_uzenetek:
        for szo in uzenet.split():
            if len(szo) > 3:
                if szo in spam_szavak:
                    spam_szavak[szo] += 1
                else:
                    spam_szavak[szo] = 1

    leggyakoribb_spam_szavak = sorted(spam_szavak.items(), key=lambda elem: elem[1], reverse=True)[:8]

    stat = {
        "osszes": len(adatok),
        "spam_db": len(spam_uzenetek),
        "ham_db": len(ham_uzenetek),
        "top_spam_szavak": leggyakoribb_spam_szavak
    }
    return stat


def statisztika_kiirasa(stat):
    print("\n--- Adathalmaz statisztika ---")
    print(f"Összes érvényes üzenet: {stat['osszes']} db")
    print(f"  - Spam üzenetek:     {stat['spam_db']} db")
    print(f"  - Nem spam (ham):    {stat['ham_db']} db")
    print("Leggyakoribb szavak a spam üzenetekben:")
    for szo, db in stat["top_spam_szavak"]:
        print(f"    {szo}: {db} alkalommal")


def modell_kiertekeles(nev, y_teszt, y_pred):
    acc = accuracy_score(y_teszt, y_pred)

    print(f"\n--- {nev} kiértékelése ---")
    print(f"Pontosság (Accuracy): {acc:.2%}")

    return {
        "nev": nev,
        "accuracy": acc
    }


def modellek_tanitasa(adatok):
    szovegek = [a["tiszta_uzenet"] for a in adatok]
    cimkek = [1 if a["kategoria"] == "spam" else 0 for a in adatok]

    X_train_szoveg, X_test_szoveg, y_train, y_test = train_test_split(
        szovegek, cimkek, test_size=0.25, random_state=42, stratify=cimkek
    )

    vektorizalo = TfidfVectorizer()
    X_train = vektorizalo.fit_transform(X_train_szoveg)
    X_test = vektorizalo.transform(X_test_szoveg)

    log_modell = LogisticRegression(random_state=42)
    log_modell.fit(X_train, y_train)
    log_pred = log_modell.predict(X_test)
    log_eredmeny = modell_kiertekeles("Logisztikus regresszió", y_test, log_pred)

    fa_modell = DecisionTreeClassifier(max_depth=5, random_state=42)
    fa_modell.fit(X_train, y_train)
    fa_pred = fa_modell.predict(X_test)
    fa_eredmeny = modell_kiertekeles("Döntési fa", y_test, fa_pred)

    return vektorizalo, log_modell, fa_modell, [log_eredmeny, fa_eredmeny]


def eredmeny_mentese(fajlnev, stat, eredmenyek):
    try:
        with open(fajlnev, "w", encoding="utf-8") as f:
        
            f.write(f"Feldolgozott üzenetek száma: {stat['osszes']} db\n")
            f.write(f"Spam: {stat['spam_db']} db | Nem spam: {stat['ham_db']} db\n\n")

            f.write("Leggyakoribb spam szavak:\n")
            for szo, db in stat["top_spam_szavak"]:
                f.write(f"  - {szo}: {db} db\n")

            f.write("\nModellek pontossága:\n")
            for e in eredmenyek:
                f.write(f"  - {e['nev']}: {e['accuracy']:.2%}\n")

        print(f"\n[Siker] A riport elmentésre került a(z) '{fajlnev}' fájlba.")
    except IOError as e:
        print(f"[Hiba] Nem sikerült menteni a riportot: {e}")


def interaktiv_teszteles(vektorizalo, modell):
    print("\n====================================================")
    print("Interaktív tesztelés (kilépéshez írd be: kilep)")
    print("====================================================")

    while True:
        try:
            sajat_uzenet = input("\nÍrj be egy teszt üzenetet: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nKilépés...")
            break

        if sajat_uzenet.lower() == "kilep":
            print("Tesztelés befejezve.")
            break

        if sajat_uzenet == "":
            print("Kérlek, írj be egy nem üres üzenetet!")
            continue

        tiszta = szoveg_tisztitas(sajat_uzenet)
        vektor = vektorizalo.transform([tiszta])
        becsles = modell.predict(vektor)[0]

        if becsles == 1:
            print(">>> Eredmény: SPAM üzenet!")
        else:
            print(">>> Eredmény: NEM SPAM (normál üzenet).")


def main():
    print("=== SPAM ÜZENETEK FELISMERÉSE ===")

    adatok = adatbeolvasas("uzenetek.csv")
    if len(adatok) == 0:
        print("Nincs feldolgozható adat, a program leáll.")
        return

    stat = statisztika_keszites(adatok)
    statisztika_kiirasa(stat)

    vektorizalo, log_modell, fa_modell, eredmenyek = modellek_tanitasa(adatok)

    eredmeny_mentese("riport.txt", stat, eredmenyek)

    interaktiv_teszteles(vektorizalo, log_modell)


if __name__ == "__main__":
    main()