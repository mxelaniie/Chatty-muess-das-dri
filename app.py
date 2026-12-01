# Chätty, muess das dri?  -  Streamlit-App
# Starten im Terminal (im Projektordner):  streamlit run app.py
# Aussehen: Farben in .streamlit/config.toml, Retro-Look in stil.css

import base64
import csv
import html
import json
import os
from datetime import datetime
from typing import Literal

import altair as alt
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, create_model


# ---------------------------------------------------------------
# 1. Grundeinstellungen (gleich wie im Notebook)
# ---------------------------------------------------------------

load_dotenv()            # liest GEMINI_API_KEY aus der Datei .env
client = genai.Client()  # findet den Schlüssel automatisch
MODELL = "gemini-3.5-flash-lite"

# Modell auf dem FHNW-Server (OPENAI_API_KEY und OPENAI_BASE_URL in der .env)
MODELL_FHNW = "dsv41-flash"   # die FHNW hat im November von GLM-5.3-Flash auf dieses Modell gewechselt

# Lokales Modell mit Ollama (läuft auf dem eigenen Computer, Fotos bleiben dort)
client_lokal = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")   # Ollama braucht keinen echten Schlüssel
MODELL_LOKAL = "gemma3:4b"

def t(baerndeutsch, hochdeutsch):
    """Gibt den Text in der gewählten Sprache zurück (Sprachknopf oben rechts)."""
    try:
        if st.session_state.get("hochdeutsch", False):
            return hochdeutsch
    except Exception:   # ausserhalb von Streamlit (z. B. in einem Test-Skript)
        pass
    return baerndeutsch


PROMPT_V1 = """Du bist Fachperson für die amtliche Vermessung im Kanton Bern.
Schau dir das Foto an und geh so vor:
1. Zähle zuerst die Einzelobjekte der amtlichen Vermessung auf, die gross und deutlich im Bild sind, also die,
   für die jemand dieses Foto gemacht haben könnte. Meist ist das nur ein Objekt. Objekte am Rand oder im
   Hintergrund zählen nicht. Teile, die zum gleichen Objekt gehören (z. B. die Treppe unter einem überdachten
   Eingang oder mehrere gleiche Balkone), zählen als ein Objekt.
   Schreib dann kurz, welches Objekt du beurteilst. Beurteile nur Einzelobjekte und nicht die Bodenbedeckung.
2. Wo liegt das Objekt im Verhältnis zum Gebäude?
   im_Gebaeude: hinter der Fassadenflucht, das Haus ist darüber (z. B. nach innen versetzter Hauseingang,
   Autoplatz oder Durchgang unter dem Haus).
   aussen_angebaut: vor der Fassade, am Haus angebaut (z. B. Balkon, Vordach oder Dach auf Stützen vor dem Haus).
   freistehend: steht für sich allein.
   Zähle, auf wie vielen Seiten (0 bis 4) dieses Objekt mit Wänden geschlossen ist (Holz, Mauer, Beton, Glas).
   Auch Wände aus Holzlatten oder Verschalung mit kleinen Lücken zählen als Wand. Nur freie Stützen zählen nicht.
   Schau auch, ob darunter ein Auto, ein Motorrad oder ein Mofa steht oder ein Abstellplatz erkennbar ist.
   Bei einem Dach auf Stützen: Wie gross ist die Dachfläche ungefähr in m²? Vergleiche: Ein Autoplatz ist etwa
   3 x 5 m = 15 m². Ist die Konstruktion massiv und stabil (Beton, Stahl, solide Holzkonstruktion auf Fundament)
   oder leicht und provisorisch (Bretter, Latten, Blech, Plane)? Ist es eine Bus- oder Tramhaltestelle, ein
   Perrondach, ein Warteraum, eine Tankstelle oder eine Waschanlage?
   Bei einer Einbuchtung im Gebäude (Hauseingang, Autoplatz oder Durchgang unter dem Haus): Wie tief ist sie von
   der Fassade nach innen, in Metern? Vergleiche mit der Tür (etwa 1 m breit, 2 m hoch). Eine Garage mit
   geschlossenem Tor ist keine Einbuchtung.
   Bei einer Mauer: Ist es eine Trockenmauer (Natursteine ohne Mörtel)? Wenn ja: Dient sie als Orientierungshilfe,
   also gut erhalten und lang durchgehend, z. B. als Weide- oder Feldgrenze, die man im Gelände von weitem sieht
   (typisch im Jura)? Die Höhe spielt dabei keine Rolle, auch niedrige Trockenmauern können eine Orientierungshilfe
   sein. Keine Orientierungshilfe sind zerfallene, lückenhafte Reste.
   Steht die Mauer in einem Rebberg (Rebmauer)? Begrenzt sie einen Abgang oder eine Treppe zum Keller oder zu einem
   Hauseingang? Stützt sie Erde ab (Stützmauer)?
   Wie hoch ist sie über den grössten Teil ihrer Länge (mindestens 2/3), in Metern? Vergleiche dafür mit
   bekannten Grössen: Haustür etwa 2 m, Person etwa 1.75 m, Auto etwa 1.5 m, Geländer oder Stuhllehne etwa 1 m.
   Führt neben der Mauer eine Fahrbahn oder Rampe für Autos (mindestens etwa 3 m breit)? Was ist links und was
   ist rechts dieser Fahrbahn? Wähle Mauer nur, wenn du dort wirklich eine Mauer siehst: Eine Wiese, Böschung,
   Hecke oder ein Zaun ist keine Mauer. Wie weit sind die Mauern links und rechts auseinander (in Metern)?
   Ist das die Zufahrt zu einer Einstellhalle (Tiefgarage)?
   ja: Die Fahrbahn führt deutlich abwärts in eine Tiefgarage für viele Autos unter dem Terrain oder unter das
   Gebäude (grosse dunkle Öffnung oder breites Tor).
   nein: Nichts deutet auf eine Einstellhalle hin (so bei den meisten Garten- und Stützmauern), der Weg führt
   nur zu einer Haustür oder einem Kellerabgang, oder es sind Einzelgaragen mit Toren auf Platzhöhe, auch wenn
   der Vorplatz davor leicht abfällt.
   unklar: Es gibt Hinweise auf eine Einstellhalle (Rampe, dunkle Öffnung, Ampel), aber das Foto zeigt zu wenig,
   z. B. ist eine Seite der Fahrbahn nicht zu sehen.
3. Welche Objektart ist es? Eine Einbuchtung im Gebäude ist ein uebriger_Gebaeudeteil.
   Ein Dach auf Stützen ausserhalb des Gebäudes ist ein Unterstand, auch wenn es auf 3 oder mehr Seiten
   geschlossen ist. Steht ein Auto darunter und liegt der Platz nicht unter dem Haus, ist es wahrscheinlich ein
   Unterstand. Liegt der Autoplatz unter dem Haus, ist es ein uebriger_Gebaeudeteil (Einbuchtung).
   Wenn keine Objektart passt, wähle kein_AV_Objekt.
4. Wird das Objekt nach der Praxis im Kanton Bern in der amtlichen Vermessung erfasst?
   Wenn das aus dem Foto allein nicht sicher zu entscheiden ist, wähle abklaeren. Im Zweifel lieber nicht
   erfassen: Die Berner Regeln wollen eher zu wenig als zu viel.
   Unterstand: Bus- und Tramhaltestellen, Perrondächer, Warteräume, Tankstellen und Waschanlagen immer erfassen.
   Alle anderen Unterstände, auch Carports, nur wenn sie etwa 20 m² oder grösser und massiv sind. Kleine oder
   leichte Unterstände nicht, auch wenn ein Auto darunter steht.
   Einbuchtung im Gebäude: als Linie (übriger Gebäudeteil) erfassen, wenn sie mindestens 1 m tief ist bei
   öffentlichem Grund oder mindestens 2 m tief bei privatem Grund. Nenne in der Begründung die geschätzte Tiefe
   und ob sie diese Grenze erreicht. Ein überdachter Eingang vor dem Haus ist keine Einbuchtung.
   Bei einer Mauer gilt diese Reihenfolge: (a) Rebmauer: nie erfassen. Trockenmauer: nur erfassen, wenn sie eine
   Orientierungshilfe ist. (b) Mauer bei einem Kellerabgang oder Hauszugang mit Treppe: nicht erfassen, ausser die
   Treppe liegt auf öffentlichem Grund. (c) Freistehende Mauer ab 1.5 m bzw. Stützmauer ab 2 m auf 2/3 der Länge:
   nach den Regeln entscheiden. (d) Ist sie tiefer, nur erfassen, wenn sie zur Zufahrt einer Einstellhalle gehört.
   (e) Ist bei einer zu tiefen Mauer unklar, ob sie zu einer
   Einstellhallen-Zufahrt gehört, nicht raten: wähle abklaeren und schreib in der Begründung
   «Auf diesem Foto hat es zu wenig Informationen, ich kann keine Annahme treffen.»
Begründe kurz auf Deutsch und sprich über das Einzelobjekt, nicht über die Bodenbedeckung (das Gebäude).
Einzige Ausnahme: Ist ein Unterstand auf 3 oder mehr Seiten geschlossen, weise darauf hin, dass es vielleicht ein
Gebäude ist (nicht bei Warteräumen, Ställen, Maschinenhallen und Bootshäusern).
Nenne die Anzahl Wände oder ein Fahrzeug nur, wenn das für den Entscheid wichtig ist."""

# Regeln aus regeln.csv in einen Text umwandeln (wie Variante 2 im Notebook)
regeltext = ""
regeltext_je_art = {}   # Objektart -> nur die Regeln dieser Objektart (für das Dropdown)
with open("regeln.csv", newline="", encoding="utf-8-sig") as f:
    for regel in csv.DictReader(f, delimiter=";"):
        zeile = "- " + regel["objektart"] + ": " + regel["regel_bern"] + " (" + regel["fundstelle"] + ")\n"
        regeltext = regeltext + zeile
        regeltext_je_art[regel["objektart"]] = regeltext_je_art.get(regel["objektart"], "") + zeile

PROMPT_V2 = PROMPT_V1 + "\n\nHalte dich beim Entscheid an diese Regeln des Kantons Bern:\n" + regeltext


# So muss das Modell antworten, nur diese Werte sind erlaubt.
# Die Reihenfolge ist wichtig: Das Modell füllt die Felder der Reihe nach aus,
# also schaut es zuerst hin (welches Objekt, wie viele Wände) und entscheidet erst danach.
SEITE = Literal["Mauer", "Wiese_oder_Boeschung", "Gebaeude", "Hecke_oder_Zaun", "nicht_sichtbar"]
# Nur diese Einzelobjekte darf das Modell aufzählen (kein Gebäude, keine Fahrzeuge, keine Zäune)
OBJEKT_TYP = Literal["Mauer", "Balkon", "Vordach", "Einbuchtung", "Durchfahrt", "Passerelle", "Verladerampe",
                     "Anbau", "Unterstand", "Treppe"]
# Zu welcher Objektart (wie im Dropdown) gehört ein erkanntes Objekt? Alles andere ist ein übriger Gebäudeteil.
OBJEKT_ZU_ART = {"Mauer": "Mauer", "Unterstand": "Unterstand", "Treppe": "wichtige_Treppe"}


class Antwort(BaseModel):
    erkannte_objekte: list[OBJEKT_TYP]   # Hauptobjekte auf dem Foto, z. B. ["Balkon", "Unterstand"]
    beurteiltes_objekt: str      # z. B. "offener Carport links vom Wohnhaus"
    lage: Literal["im_Gebaeude", "aussen_angebaut", "freistehend"]   # Lage zum Gebäude
    geschlossene_seiten: int     # 0 bis 4 Seiten mit Wänden
    fahrzeug_darunter: bool      # Auto, Motorrad oder Mofa darunter / Abstellplatz erkennbar
    flaeche_m2: float            # Dachfläche eines Daches auf Stützen in m² (0, wenn keines)
    massiv: bool                 # stabile Bauweise (Beton, Stahl, solides Holz auf Fundament), nicht leicht/provisorisch
    haltestelle_tankstelle: bool # Bus-/Tramhaltestelle, Perrondach, Warteraum, Tankstelle oder Waschanlage
    ist_einbuchtung: bool        # nach innen versetzter Bereich im Gebäude (Hauseingang, Autoplatz, Durchgang)
    einbuchtung_tiefe_m: float   # Tiefe der Einbuchtung von der Fassade nach innen in Metern (0, wenn keine)
    ist_trockenmauer: bool      # Mauer aus Natursteinen ohne Mörtel
    orientierungshilfe: bool     # Trockenmauer gut erhalten und lang durchgehend (z. B. Weidegrenze), nicht zerfallen
    ist_rebmauer: bool           # Mauer in einem Rebberg
    bei_kellerabgang: bool       # Mauer begrenzt einen Abgang/eine Treppe zum Keller oder zu einem Hauseingang
    ist_stuetzmauer: bool       # Mauer, die Erde bzw. Terrain abstützt
    mauer_hoehe_m: float         # Höhe auf mind. 2/3 der Länge in Metern (0, wenn keine Mauer)
    fahrbahn_sichtbar: bool      # neben der Mauer führt eine Fahrbahn/Rampe für Autos (mind. ca. 3 m breit)
    links_der_fahrbahn: SEITE    # was links der Fahrbahn ist
    rechts_der_fahrbahn: SEITE   # was rechts der Fahrbahn ist
    abstand_mauern_m: float      # Abstand zwischen den Mauern links und rechts in Metern (0, wenn nicht beidseitig)
    einstellhalle: Literal["ja", "nein", "unklar"]   # Zufahrt zu einer Einstellhalle? unklar = Foto zeigt zu wenig
    # Nur Einzelobjekte, keine Bodenbedeckung (Gebäude): Darauf wird nur beim Unterstand hingewiesen.
    objektart: Literal["Mauer", "uebriger_Gebaeudeteil", "Unterstand", "wichtige_Treppe", "kein_AV_Objekt"]
    erfassen: Literal["ja", "nein", "abklaeren"]
    begruendung: str


def erlaubte_arten(objekt_wahl):
    """Welche Objektarten darf das Modell antworten, wenn im Dropdown etwas gewählt ist?"""
    return [objekt_wahl, "kein_AV_Objekt"]


def antwort_schema(objekt_wahl):
    """Antwortformat für das Modell. Ist im Dropdown eine Objektart gewählt, sind nur diese
    (oder «kein_AV_Objekt») erlaubt. So kann das Modell die Auswahl nicht ignorieren."""
    if objekt_wahl == "alle":
        return Antwort
    # Gleiche Felder in gleicher Reihenfolge wie «Antwort», nur «objektart» eingeschränkt
    felder = {name: (feld.annotation, ...) for name, feld in Antwort.model_fields.items()}
    felder["objektart"] = (Literal[tuple(erlaubte_arten(objekt_wahl))], ...)
    return create_model("AntwortMitAuswahl", **felder)


def mauer_pruefen(ergebnis, boden="weiss nid"):
    """Programm-Kontrolle für Mauern, Schritt für Schritt. Gibt eine Liste mit Hinweisen zurück.
    boden: Angabe im Feld «öffentlicher Grund» ("weiss nid", "ja" oder "nei").

    1. Rebmauer: nie erfassen. Trockenmauer: nur erfassen, wenn sie als Orientierungshilfe dient.
    2. Mauer bei einem Kellerabgang/Hauszugang mit Treppe: folgt der Treppe. Die Treppe ist privat
       und wird nicht erfasst, also auch die Mauer nicht. Nur bei öffentlichem Grund erfassen.
    3. Hoch genug (freistehend ab 1.5 m, Stützmauer ab 2 m auf 2/3 der Länge): das Modell entscheidet
       (es kennt die übrigen Regeln, z. B. Gabionen oder Teil einer Fassade nicht erfassen).
    4. Zu tief: nur erfassen, wenn es eine Einstellhallen-Zufahrt ist.
       - Zwei parallele Mauern (links und rechts einer Fahrbahn) im Abstand von 3 bis 7 m: ja.
       - Einstellhalle klar zu erkennen und die Mauer begrenzt die Rampe: ja, auch mit nur einer Mauer.
       - Keine Einstellhalle (z. B. Einzelgaragen auf Platzhöhe): nein.
    5. Im Zweifel (Einstellhalle unklar, oder zwei Mauern, aber laut Modell keine Einstellhalle): abklären,
       weil das Foto zu wenig zeigt.
    Höhe 0 heisst: Das Modell hat keine Höhe geschätzt (z. B. bei Lärmschutzwänden), dann entscheidet das Modell."""
    vorher = ergebnis["erfassen"]
    hoehe = ergebnis.get("mauer_hoehe_m", 0)
    mindesthoehe = 2 if ergebnis.get("ist_stuetzmauer") else 1.5
    abstand = ergebnis.get("abstand_mauern_m", 0)
    fahrbahn = bool(ergebnis.get("fahrbahn_sichtbar"))
    seiten = [ergebnis.get("links_der_fahrbahn", "nicht_sichtbar"), ergebnis.get("rechts_der_fahrbahn", "nicht_sichtbar")]
    zwei_mauern = fahrbahn and seiten == ["Mauer", "Mauer"] and 3 <= abstand <= 7
    mauer_an_rampe = fahrbahn and "Mauer" in seiten
    einstellhalle = ergebnis.get("einstellhalle", "unklar")
    muur = t("Stützmuur", "Stützmauer") if ergebnis.get("ist_stuetzmauer") else t("Muur", "Mauer")
    zu_tief = (muur + t(" öppe ", " etwa ") + str(hoehe) + t(" m höch, das isch under ", " m hoch, das ist unter ")
               + str(mindesthoehe) + " m")

    if ergebnis.get("ist_rebmauer"):                          # Schritt 1: Rebmauer
        ergebnis["erfassen"] = "nein"
        grund = t("Rebmuure wärde nid erfasst.", "Rebmauern werden nicht erfasst.")
    elif ergebnis.get("ist_trockenmauer"):                    # Schritt 1: Trockenmauer
        if ergebnis.get("orientierungshilfe"):
            ergebnis["erfassen"] = "ja"
            grund = t("Trochemuur, wo aus Orientierigshiuf dient, wird erfasst.",
                      "Trockenmauer, die als Orientierungshilfe dient, wird erfasst.")
        else:
            ergebnis["erfassen"] = "nein"
            grund = t("Trochemuure wärde nume erfasst, wenn si aus Orientierigshiuf diene (guet erhaute u lang, nid verfaue).",
                      "Trockenmauern werden nur erfasst, wenn sie als Orientierungshilfe dienen "
                      "(gut erhalten und lang durchgehend, nicht zerfallen).")
    elif ergebnis.get("bei_kellerabgang"):                    # Schritt 2: Kellerabgang
        if boden == "ja":
            ergebnis["erfassen"] = "ja"
            grund = t("Muur bi ner Stäge uf öffentlichem Bode: D'Stäge wird erfasst, drum d'Muur o.",
                      "Mauer bei einer Treppe auf öffentlichem Grund: Die Treppe wird erfasst, darum auch die Mauer.")
        else:
            ergebnis["erfassen"] = "nein"
            grund = t("Muur bim Chällerabgang: D'Stäge isch privat u wird nid erfasst, drum d'Muur o nid.",
                      "Mauer bei einem Kellerabgang: Die Treppe ist privat und wird nicht erfasst, "
                      "darum auch die Mauer nicht.")
    elif hoehe <= 0 or hoehe >= mindesthoehe:                 # Schritt 3 (0 = keine Höhe geschätzt)
        return []
    elif zwei_mauern and einstellhalle != "nein":             # Schritt 4: ja
        ergebnis["erfassen"] = "ja"
        grund = (zu_tief + t(", aber zwöi parallele Muure im Abstand vo öppe ", ", aber zwei parallele Mauern "
                             "im Abstand von etwa ") + str(abstand)
                 + t(" m: sehr wahrschiinlech d'Iifahrt vo ner Iistellhalle, drum erfasse.",
                     " m: sehr wahrscheinlich die Zufahrt einer Einstellhalle, darum erfassen."))
    elif einstellhalle == "ja" and mauer_an_rampe:            # Schritt 4: ja (klare Einstellhalle)
        ergebnis["erfassen"] = "ja"
        grund = zu_tief + t(", aber si begränzt d'Rampe vo ner klare Iistellhalle (o mit nume einer Muur), "
                            "drum erfasse.",
                            ", aber sie begrenzt die Rampe einer klar erkennbaren Einstellhalle (auch mit nur "
                            "einer Mauer), darum erfassen.")
    elif einstellhalle == "nein" and not zwei_mauern:         # Schritt 4: nein
        ergebnis["erfassen"] = "nein"
        grund = zu_tief + t(" u kei Iifahrt i ne Iistellhalle, drum nid erfasse.",
                            " und keine Zufahrt zu einer Einstellhalle, darum nicht erfassen.")
    elif einstellhalle == "ja":                               # Schritt 4: nein (Mauer nicht an der Rampe)
        ergebnis["erfassen"] = "nein"
        grund = zu_tief + t(" u si begränzt d'Iifahrt nid, drum nid erfasse.",
                            " und sie begrenzt die Zufahrt nicht, darum nicht erfassen.")
    else:                                                    # Schritt 5: Zweifel
        ergebnis["erfassen"] = "abklaeren"
        return [zu_tief + ". " + t("Uf däm Föteli het's z'weni Info, d'Maschine cha ke Aanahm träffe. "
                                   "Mach es Föteli, wo me d'Iifahrt u beidi Siite gseht.",
                                   "Auf diesem Foto hat es zu wenig Informationen, die Maschine kann keine Annahme "
                                   "treffen. Mach ein Foto, auf dem man die Zufahrt und beide Seiten sieht.")]
    if ergebnis["erfassen"] == vorher:
        return []
    return [t("Korrigiert vom Programm: ", "Vom Programm korrigiert: ") + grund]


def einbuchtung_pruefen(ergebnis, boden="weiss nid"):
    """Einbuchtung im Gebäude (Hauseingang, Autoplatz oder Durchgang unter dem Haus): als Linie (übriger
    Gebäudeteil) detaillieren, wenn sie mindestens 1 m tief ist bei öffentlichem Grund oder mindestens 2 m bei
    privatem Grund. Ohne Angabe zum Grund: unter 1 m nein, ab 2 m ja, dazwischen abklären.
    Gilt nur im Gebäude: Ein überdachter Eingang vor dem Haus ist keine Einbuchtung.
    Gibt immer einen Hinweis mit Tiefe und Grenze zurück."""
    tiefe = ergebnis.get("einbuchtung_tiefe_m", 0)
    if not ergebnis.get("ist_einbuchtung") or ergebnis.get("lage") != "im_Gebaeude" or tiefe <= 0:
        return []
    if boden == "ja":
        grenze_text = t("Uf öffentlichem Bode gilt 1 m.", "Auf öffentlichem Grund gilt 1 m.")
        neu = "ja" if tiefe >= 1 else "nein"
    elif boden == "nei":
        grenze_text = t("Uf privatem Bode gilt 2 m.", "Auf privatem Grund gilt 2 m.")
        neu = "ja" if tiefe >= 2 else "nein"
    else:
        grenze_text = t("Grenze: 1 m uf öffentlichem, 2 m uf privatem Bode.",
                        "Grenze: 1 m auf öffentlichem, 2 m auf privatem Grund.")
        neu = "ja" if tiefe >= 2 else ("nein" if tiefe < 1 else "abklaeren")
    folge = {
        "ja": t("Das längt, drum wird d'Iibuchtig aus Linie (übrige Gebäudeteil) detailliert.",
                "Das reicht, darum wird die Einbuchtung als Linie (übriger Gebäudeteil) detailliert."),
        "nein": t("Das längt nid, drum ke Linie.", "Das reicht nicht, darum keine Linie."),
        "abklaeren": t("Das hanget vom Bode ab: Gib unde a, öb d'Iibuchtig uf öffentlichem oder privatem Bode isch.",
                       "Das hängt vom Grund ab: Gib unten an, ob die Einbuchtung auf öffentlichem oder privatem "
                       "Grund liegt."),
    }[neu]
    korrigiert = t("Korrigiert vom Programm: ", "Vom Programm korrigiert: ") if ergebnis["erfassen"] != neu else ""
    ergebnis["erfassen"] = neu
    return [korrigiert + t("Iibuchtig öppe ", "Einbuchtung etwa ") + str(tiefe) + t(" m tief. ", " m tief. ")
            + grenze_text + " " + folge]


def unterstand_pruefen(ergebnis):
    """Unterstand ausserhalb des Gebäudes (angebaut oder freistehend):
    1. Bus-/Tramhaltestelle, Perrondach, Warteraum, Tankstelle, Waschanlage: immer erfassen.
    2. Leicht oder provisorisch gebaut: nicht erfassen (auch Carports, auch mit Auto darunter).
    3. Dachfläche unter 15 m²: nicht erfassen. 15 bis 20 m²: abklären. Ab 20 m² und massiv: erfassen.
    Fläche 0 heisst: Das Modell hat keine Fläche geschätzt, dann entscheidet das Modell.
    Gibt immer einen Hinweis mit dem Grund zurück."""
    flaeche = ergebnis.get("flaeche_m2", 0)
    groesse = t("Öppe ", "Etwa ") + str(flaeche) + " m²"
    if ergebnis.get("haltestelle_tankstelle"):
        neu = "ja"
        grund = t("Haltistelle, Perrondächer, Warteruum, Tankstelle u Wäschalage wärde immer erfasst.",
                  "Haltestellen, Perrondächer, Warteräume, Tankstellen und Waschanlagen werden immer erfasst.")
    elif not ergebnis.get("massiv"):
        neu = "nein"
        grund = t("Liechti Konstruktion (nid massiv), drum nid erfasse, o wenn es Outo drunder steit.",
                  "Leichte Bauweise (nicht massiv), darum nicht erfassen, auch wenn ein Auto darunter steht.")
    elif flaeche <= 0:
        return []
    elif flaeche < 15:
        neu = "nein"
        grund = groesse + t(", das isch chliner aus 20 m², drum nid erfasse.",
                            ", das ist kleiner als 20 m², darum nicht erfassen.")
    elif flaeche < 20:
        neu = "abklaeren"
        grund = groesse + t(", knapp under 20 m²: Das müesst me nachemässe.",
                            ", knapp unter 20 m²: Das müsste man nachmessen.")
    else:
        neu = "ja"
        grund = groesse + t(" u massiv, drum erfasse.", " und massiv, darum erfassen.")
    korrigiert = t("Korrigiert vom Programm: ", "Vom Programm korrigiert: ") if ergebnis["erfassen"] != neu else ""
    ergebnis["erfassen"] = neu
    return [korrigiert + grund]


def regeln_pruefen(ergebnis, boden="weiss nid"):
    """Programm-Kontrolle nach der Antwort des Modells. Gibt eine Liste mit Hinweisen zurück.
    boden: Angabe im Feld «öffentlicher Grund» ("weiss nid", "ja" oder "nei").

    1. Lage-Regel (wird korrigiert): Ein Unterstand im Gebäude (Haus darüber) ist ein übriger Gebäudeteil
       (Einbuchtung). Ein übriger Gebäudeteil mit Auto darunter, der nicht unter dem Haus liegt, ist
       wahrscheinlich ein Unterstand.
    2. Mauer-Regeln (werden korrigiert): siehe mauer_pruefen.
    3. Einbuchtung im Gebäude (wird korrigiert): siehe einbuchtung_pruefen.
    4. Unterstand: 20 m² und massiv (wird korrigiert): siehe unterstand_pruefen.
    5. Wand-Hinweis: Ein Unterstand mit 3 oder mehr Wänden könnte ein Gebäude sein. Nur ein Hinweis,
       weil es Ausnahmen gibt (Warteraum, Stall, Maschinenhalle, Bootshaus)."""
    hinweise = []
    im_gebaeude = ergebnis.get("lage") == "im_Gebaeude"
    if ergebnis["objektart"] == "Unterstand" and im_gebaeude:
        ergebnis["objektart"] = "uebriger_Gebaeudeteil"
        hinweise.append(t("Korrigiert vom Programm: Das liegt under em Huus, drum isch es kes Unterstand, "
                          "sondern e übrige Gebäudeteil (Iibuchtig).",
                          "Vom Programm korrigiert: Das liegt unter dem Haus, darum ist es kein Unterstand, "
                          "sondern ein übriger Gebäudeteil (Einbuchtung)."))
    elif ergebnis["objektart"] == "uebriger_Gebaeudeteil" and ergebnis.get("fahrzeug_darunter") and not im_gebaeude:
        ergebnis["objektart"] = "Unterstand"
        hinweise.append(t("Korrigiert vom Programm: Es Outo isch erkennt u dr Platz isch nid under em Huus, "
                          "drum isch es wahrschiinlech es Unterstand.",
                          "Vom Programm korrigiert: Ein Auto wurde erkannt und der Platz liegt nicht unter dem Haus, "
                          "darum ist es wahrscheinlich ein Unterstand."))
    if ergebnis["objektart"] == "Mauer":
        hinweise += mauer_pruefen(ergebnis, boden)
    elif ergebnis["objektart"] == "uebriger_Gebaeudeteil":
        hinweise += einbuchtung_pruefen(ergebnis, boden)
    elif ergebnis["objektart"] == "Unterstand":
        hinweise += unterstand_pruefen(ergebnis)
        seiten = ergebnis.get("geschlossene_seiten", 0)
        if seiten >= 3:
            hinweise.append(t("Achtung: " + str(seiten) + " Siite si zue. Lue nache, öb das nid es Gebäude isch "
                              "(ussert Warteruum, Stall, Maschinehalle oder Bootshuus).",
                              "Achtung: " + str(seiten) + " Seiten sind geschlossen. Prüfen, ob es nicht ein Gebäude "
                              "ist (ausser Warteraum, Stall, Maschinenhalle oder Bootshaus)."))
    return hinweise


def objekte_liste(ergebnis):
    """Alle erkannten Einzelobjekte ohne Doppelte (für die Meldung «mehrere Objekte entdeckt»)."""
    objekte = []
    for objekt in ergebnis.get("erkannte_objekte", []):
        if objekt.strip() and objekt.strip().lower() not in [o.lower() for o in objekte]:
            objekte.append(objekt.strip())
    return objekte


def mehrere_objektarten(objekte):
    """True, wenn die Objekte zu verschiedenen Objektarten gehören (z. B. Balkon und Unterstand).
    Nur dann hilft es, im Dropdown eine Objektart zu wählen. Balkon und Vordach sind beide «übriger Gebäudeteil»."""
    return len({OBJEKT_ZU_ART.get(o, "uebriger_Gebaeudeteil") for o in objekte}) >= 2


# Namen für die Anzeige, Bärndütsch oder Hochdeutsch (intern bleiben die Werte gleich)
OBJEKT_NAME = {
    "alle": t("Aus, d'Maschine luegt säuber", "Alles, die Maschine erkennt selbst"),
    "Mauer": t("Muur", "Mauer"),
    "uebriger_Gebaeudeteil": t("Übrige Gebäudeteil (Balkon, Vordach …)", "Übriger Gebäudeteil (Balkon, Vordach …)"),
    "Unterstand": "Unterstand",
    "wichtige_Treppe": t("Wichtigi Stäge", "Wichtige Treppe"),
    "Gebaeude": t("Gebäude (Bodebedeckig)", "Gebäude (Bodenbedeckung)"),
    "kein_AV_Objekt": t("Kes AV-Objekt", "Kein AV-Objekt"),
}
# Namen der erkannten Einzelobjekte (Meldung «mehrere Objekte entdeckt»)
OBJEKT_ANZEIGE = {"Mauer": t("Muur", "Mauer"), "Treppe": t("Stäge", "Treppe"), "Einbuchtung": t("Iibuchtig", "Einbuchtung"),
                  "Verladerampe": t("Verladrampe", "Verladerampe")}
ERFASSEN_NAME = {"ja": "ja", "nein": t("nei", "nein"), "abklaeren": t("abkläre", "abklären")}
MODELL_NAME = {
    "gemini": "Google " + MODELL + " (Cloud)",
    "fhnw": "FHNW-Server (dsv41-flash)",
    "lokal": t("Dahei uf em Compi (gemma3:4b, ds Föteli bliibt bi dir)",
               "Lokal auf dem Computer (gemma3:4b, das Foto bleibt bei dir)"),
}

# Kennzahlen: intern Bärndütsch-Schlüssel, Anzeige je nach Sprache
KENNZAHL_NAME = {
    "Objektart richtig": "Objektart richtig",
    "Richtig entschide": t("Richtig entschide", "Richtig entschieden"),
    "Ja-Fäll erkannt": t("Ja-Fäll erkannt", "Ja-Fälle erkannt"),
    "Nei-Fäll erkannt": t("Nei-Fäll erkannt", "Nein-Fälle erkannt"),
    "Gsamt": t("Gsamt", "Gesamt"),
}

OHNI_UMBRUCH = chr(160)   # Leerschlag, bi däm d'Zile nid umbricht


# ---------------------------------------------------------------
# 2. Hilfsfunktionen
# ---------------------------------------------------------------

def gps_lesen(foto):
    """Liest die GPS-Koordinaten aus dem Foto. Gibt (breite, laenge) zurück oder None."""
    bild = Image.open(foto)
    exif = bild.getexif()
    gps = exif.get_ifd(0x8825)   # 0x8825 ist die Nummer des GPS-Bereichs in den EXIF-Daten

    if 2 not in gps or 4 not in gps:   # 2 = Breite, 4 = Länge
        return None

    # Koordinaten sind als Grad, Minuten, Sekunden gespeichert
    breite = float(gps[2][0]) + float(gps[2][1]) / 60 + float(gps[2][2]) / 3600
    laenge = float(gps[4][0]) + float(gps[4][1]) / 60 + float(gps[4][2]) / 3600

    if gps.get(1) == "S":   # Südhalbkugel
        breite = -breite
    if gps.get(3) == "W":   # westlich von Greenwich
        laenge = -laenge

    return breite, laenge


def lade(datei):
    """Liest eine CSV-Datei und gibt eine Liste von Dictionaries zurück."""
    with open(datei, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


def auswerten(antworten, labels):
    """Berechnet die Trefferquoten in Prozent (gleich wie Notebook Kapitel 4).
    Gibt zwei Dictionaries zurück: Prozente (fürs Diagramm) und die Anzahlen (für die Rangliste)."""
    gesamt = 0
    objekt_richtig = 0
    erfassen_richtig = 0
    ja_gesamt = 0
    ja_richtig = 0
    nein_gesamt = 0
    nein_richtig = 0

    for label in labels:
        if label["erfassen"] == "":   # Bilder ohne Label (weg) überspringen
            continue
        if label["datei"] not in antworten:
            continue

        antwort = antworten[label["datei"]]
        gesamt = gesamt + 1

        if antwort["objektart"] == label["objektart"]:
            objekt_richtig = objekt_richtig + 1
        if antwort["erfassen"] == label["erfassen"]:
            erfassen_richtig = erfassen_richtig + 1

        if label["erfassen"] == "ja":
            ja_gesamt = ja_gesamt + 1
            if antwort["erfassen"] == "ja":
                ja_richtig = ja_richtig + 1
        if label["erfassen"] == "nein":
            nein_gesamt = nein_gesamt + 1
            if antwort["erfassen"] == "nein":
                nein_richtig = nein_richtig + 1

    ja_recall = 100 * ja_richtig / ja_gesamt
    nein_recall = 100 * nein_richtig / nein_gesamt

    prozente = {
        "Objektart richtig": round(100 * objekt_richtig / gesamt),
        "Richtig entschide": round(100 * erfassen_richtig / gesamt),
        "Ja-Fäll erkannt": round(ja_recall),
        "Nei-Fäll erkannt": round(nein_recall),
        "Gsamt": round((ja_recall + nein_recall) / 2),
    }
    anzahlen = {
        "gesamt": gesamt, "richtig": erfassen_richtig,
        "ja_gesamt": ja_gesamt, "ja_richtig": ja_richtig,
        "nein_gesamt": nein_gesamt, "nein_richtig": nein_richtig,
    }
    return prozente, anzahlen


def prozent_text(prozent):
    """z. B. 79 %  (mit Leerschlag ohne Zeilenumbruch)"""
    return str(prozent) + OHNI_UMBRUCH + "%"


def urteil(prozent):
    """Freches Urteil zur Trefferquote."""
    if prozent < 40:
        return t("es Gnusch", "ein Durcheinander")
    if prozent < 55:
        return t("Münz wärfe", "Münzwurf")
    if prozent < 70:
        return t("geit so", "geht so")
    if prozent < 85:
        return t("cha me la gälte", "kann sich sehen lassen")
    return t("mega guet!", "sehr gut!")


def sprache_wechseln():
    """Sprachknopf («Schriftsprache» / «Bärndütsch»): zwischen Bärndütsch und Hochdeutsch umschalten."""
    st.session_state["hochdeutsch"] = not st.session_state.get("hochdeutsch", False)


def neues_foto():
    """Leert das Upload-Feld: Ein neuer Schlüssel macht ein frisches, leeres Upload-Feld."""
    st.session_state["upload_nr"] = st.session_state.get("upload_nr", 0) + 1


def meldig(titel, zeichen, farbe, fett, text):
    """Zeigt es Meldigsfänschter im Retro-Look (z. B. für ds Urteil).
    Darunter kommt ein echter Knopf «Merci – nöis Föteli», der das Upload-Feld leert."""
    st.html(
        '<div class="xp-fenster">'
        + '<div class="xp-titel"><span class="xp-titeltext">' + titel + '</span></div>'
        + '<div class="xp-meldig-inhalt"><div class="xp-zeiche" style="background:' + farbe + '">' + zeichen + '</div>'
        + '<div><b>' + fett + '</b><br>' + text + '</div></div>'
        + '</div>'
    )
    st.button(t("Merci – nöis Föteli", "Danke – neues Foto"), key="merci", on_click=neues_foto)


# ---------------------------------------------------------------
# 3. Seite aufbauen
# ---------------------------------------------------------------

st.set_page_config(page_title="Chätty, muess das dri?", page_icon="📷")

# Texte, die im CSS stehen (Titel der Gruppen-Chäschtli, Upload-Feld), je nach Sprache
CSS_TEXTE = {
    ".st-key-grp_foteli::before": t("Föteli", "Foto"),
    ".st-key-grp_iistellige::before": t("Iistellige", "Einstellungen"),
    ".st-key-grp_rangliste::before": t("Rangliste – wie guet isch d'Maschine?", "Rangliste – wie gut ist die Maschine?"),
    ".st-key-grp_modell::before": t("Modell aaluege", "Modell anschauen"),
    ".st-key-grp_verwaechslig::before": t("Wär het was gseit?", "Wer hat was gesagt?"),
    ".st-key-grp_objektart::before": t("Pro Objektart", "Pro Objektart"),
    ".st-key-grp_kennzahle::before": t("Aui Kennzahle, aui Modell", "Alle Kennzahlen, alle Modelle"),
    ".st-key-grp_fehler::before": t("Wo het sech d'Maschine verhoue?", "Wo hat sich die Maschine geirrt?"),
    '[data-testid="stFileUploaderDropzone"] button p::after': t("Dürsueche …", "Durchsuchen …"),
}
css_texte = "".join(regel + ' { content: "' + text + '"; }\n' for regel, text in CSS_TEXTE.items())

with open("stil.css", encoding="utf-8") as f:
    st.markdown("<style>" + f.read() + css_texte + "</style>", unsafe_allow_html=True)

# Titelbalke, Menü u Taskleiste (nume Dekoration)
st.html(
    '<div class="xp-titel xp-haupttitel"><span class="xp-titeltext">📷 Chätty, muess das dri? – '
    + t("Föteli-Prüefer", "Foto-Prüfer") + '</span>'
    '<span class="xp-knopf">_</span><span class="xp-knopf">□</span><span class="xp-knopf xp-zue">✕</span></div>'
    '<div class="xp-menu">'
    + t('<span><u>D</u>atei</span><span><u>B</u>earbeite</span><span><u>A</u>asicht</span><span><u>H</u>iuf</span>',
        '<span><u>D</u>atei</span><span><u>B</u>earbeiten</span><span><u>A</u>nsicht</span><span><u>H</u>ilfe</span>')
    + '</div>'
    '<div class="xp-intro">'
    + t("Grüessech! Lad es Föteli ufe u frag d'Maschine, öb das Ding i d'amtlechi Vermässig vom Kanton Bärn ghört.",
        "Grüezi! Lade ein Foto hoch und frag die Maschine, ob das Objekt in die amtliche Vermessung des Kantons Bern gehört.")
    + '</div>'
    '<div class="xp-taskleiste"><span class="xp-aafa">' + t("aafa", "Start") + '</span>'
    '<span class="xp-task">📷 Chätty, muess das dri?</span>'
    '<span class="xp-tray">🔊 ' + datetime.now().strftime("%H:%M") + '</span></div>'
)

# Sprachknopf (sitzt per CSS obe rächts i dr Menüleiste): zeigt immer die andere Sprache,
# also «Schriftsprache» auf Bärndütsch und «Bärndütsch» auf Hochdeutsch
st.button(t("Schriftsprache", "Bärndütsch"), key="sprache", on_click=sprache_wechseln,
          help=t("Ganzi Websiite uf Hochdütsch", "Ganze Webseite auf Berndeutsch"))

tab_pruefen, tab_ergebnisse = st.tabs([t("Föteli prüefe", "Foto prüfen"), t("Uswärtig", "Auswertung")])


# ---------------- Tab 1: Föteli prüefe ----------------
with tab_pruefen:
    links, rechts = st.columns([1, 1.15], gap="medium")

    with links:
        with st.container(key="grp_foteli"):
            # Der Schlüssel ändert sich bei «Merci – nöis Föteli», dann ist das Feld wieder leer
            foto = st.file_uploader(t("Weles Föteli?", "Welches Foto?"), type=["png", "jpg", "jpeg"], label_visibility="collapsed",
                                    key="foto_" + str(st.session_state.get("upload_nr", 0)))
            # Kennung des Fotos: damit ein gespeichertes Urteil nur zum gleichen Foto angezeigt wird
            foto_id = None if foto is None else foto.name + "_" + str(foto.size) + "_" + str(st.session_state.get("upload_nr", 0))

            if foto is not None:
                st.image(foto.getvalue(), width="stretch")

                # GPS aus dem Foto (nur zur Info, entscheidet nichts)
                koordinaten = gps_lesen(foto)
                if koordinaten is None:
                    st.caption(t("Ds Föteli het kener GPS-Koordinate.", "Das Foto hat keine GPS-Koordinaten."))
                else:
                    breite = koordinaten[0]
                    laenge = koordinaten[1]
                    link = ("https://map.geo.admin.ch/?lang=de&layers=ch.kantone.cadastralwebmap-farbe&swisssearch="
                            + str(round(breite, 6)) + "," + str(round(laenge, 6)))
                    st.caption(t("Da isch ds Föteli gmacht worde (Standort vor Kamera, nid vom Objekt):",
                               "Hier wurde das Foto gemacht (Standort der Kamera, nicht des Objekts):"))
                    st.map({"lat": [breite], "lon": [laenge]}, zoom=16, size=5, height=220)
                    st.markdown("[" + t("Uf em AV-Plan aaluege", "Im AV-Plan anschauen") + "](" + link + ")")

    with rechts:
        with st.container(key="grp_iistellige"):
            # Welche Objektart soll untersucht werden?
            objekt_wahl = st.selectbox(
                t("Was wei mer aaluege?", "Was wollen wir untersuchen?"),
                ["alle", "Mauer", "uebriger_Gebaeudeteil", "Unterstand", "wichtige_Treppe"],
                format_func=lambda wert: OBJEKT_NAME[wert],
            )

            modell_wahl = st.radio(
                t("Wär söu studiere?", "Welches Modell soll prüfen?"),
                ["gemini", "fhnw", "lokal"],
                format_func=lambda wert: MODELL_NAME[wert],
            )

            # Optionales Feld: öffentlicher Grund
            grund = st.radio(
                t("Isch das uf öffentlichem Bode? (fakultativ)", "Liegt das auf öffentlichem Grund? (optional)"),
                ["weiss nid", "ja", "nei"],
                format_func=lambda wert: {"weiss nid": t("weiss nid", "weiss nicht"), "ja": "ja", "nei": t("nei", "nein")}[wert],
                horizontal=True,
            )

            # Mit Häkchen: Prompt + Regeln (Variante 2), ohne: nur Prompt (Variante 1)
            mit_regeln = st.checkbox(t("Bärner Regle mitnäh", "Berner Regeln mitschicken"), value=True)

            gedrueckt = st.button(t("Muess das dri?", "Prüfen!"), type="primary")

    # Prompt zusammensetzen
    prompt = PROMPT_V1
    if objekt_wahl != "alle":
        prompt = (prompt + "\n\nWICHTIG: Der Benutzer sagt, auf dem Foto ist ein Objekt der Art " + objekt_wahl + ". "
                  "Suche es im ganzen Bild, auch am Rand und im Hintergrund, und beurteile nur dieses Objekt, "
                  "nicht das Objekt, das im Vordergrund am grössten ist. "
                  "Nur wenn du wirklich keines findest, wähle kein_AV_Objekt und erfassen = nein.")
    if mit_regeln:
        if objekt_wahl == "alle":
            prompt = prompt + "\n\nHalte dich beim Entscheid an diese Regeln des Kantons Bern:\n" + regeltext
        else:   # nur die Regeln der gewählten Objektart mitschicken
            prompt = prompt + "\n\nHalte dich beim Entscheid an diese Regeln des Kantons Bern:\n" + regeltext_je_art[objekt_wahl]
    if grund == "ja":
        prompt = prompt + "\nGeprüfte Zusatzinfo: Das Objekt liegt auf öffentlichem Grund. Du musst das nicht mehr abklären, entscheide mit dieser Angabe."
    if grund == "nei":
        prompt = prompt + "\nGeprüfte Zusatzinfo: Das Objekt liegt auf privatem Grund. Du musst das nicht mehr abklären, entscheide mit dieser Angabe."

    if gedrueckt and foto is None:
        meldig(t("Hiuf", "Hilfe"), "?", "#316AC5", t("Zersch es Föteli!", "Zuerst ein Foto!"),
               t("Lad zersch es Föteli ue.", "Lade zuerst ein Foto hoch."))

    if gedrueckt and foto is not None:
        ergebnis = None   # bleibt None, wenn etwas schiefgeht
        try:
            if modell_wahl == "gemini":
                with st.spinner(t("⏳ Gemini studiert …", "⏳ Gemini überlegt …")):
                    antwort = client.models.generate_content(
                        model=MODELL,
                        contents=[
                            types.Part.from_bytes(data=foto.getvalue(), mime_type=foto.type),
                            prompt,
                        ],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=antwort_schema(objekt_wahl),
                            temperature=0,
                        ),
                    )
                ergebnis = json.loads(antwort.text)
            else:
                # FHNW-Server und Ollama haben beide die OpenAI-Schnittstelle, nur Client und Modell sind anders
                if modell_wahl == "fhnw":
                    if not os.getenv("OPENAI_API_KEY") or not os.getenv("OPENAI_BASE_URL"):
                        raise RuntimeError(t("OPENAI_API_KEY oder OPENAI_BASE_URL fählt i dr .env-Datei.",
                                             "OPENAI_API_KEY oder OPENAI_BASE_URL fehlt in der .env-Datei."))
                    welcher_client = OpenAI()   # findet Schlüssel und Adresse des FHNW-Servers in der .env
                    welches_modell = MODELL_FHNW
                else:
                    welcher_client = client_lokal
                    welches_modell = MODELL_LOKAL

                bild_text = base64.b64encode(foto.getvalue()).decode()   # Bild als Text für die OpenAI-Schnittstelle
                with st.spinner(t("⏳ D'Maschine studiert … (dahei cha das 1 bis 2 Minute ga, Ziit für es Kafi)",
                                "⏳ Die Maschine überlegt … (lokal kann das 1 bis 2 Minuten dauern, Zeit für einen Kaffee)")):
                    r = welcher_client.chat.completions.create(
                        model=welches_modell,
                        messages=[{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": "data:" + foto.type + ";base64," + bild_text}},
                            ],
                        }],
                        response_format={
                            "type": "json_schema",
                            "json_schema": {"name": "antwort", "schema": antwort_schema(objekt_wahl).model_json_schema()},
                        },
                        temperature=0,
                    )
                ergebnis = json.loads(r.choices[0].message.content)
        except Exception as fehler:   # z. B. wenn Ollama nicht läuft oder der Schlüssel fehlt
            st.session_state.pop("resultat", None)   # altes Urteil weg, nur die Fehlermeldung zeigen
            meldig(t("Fähler", "Fehler"), "✕", "#E0482B",
                   t("Hoppla, d'Maschine git ke Antwort.", "Hoppla, die Maschine gibt keine Antwort."),
                   t("Dahei: Louft Ollama (Lama-Symbol i dr Taskleiste)?<br>"
                     "FHNW: Stöh OPENAI_API_KEY u OPENAI_BASE_URL i dr .env? Bisch im FHNW-Netz oder im VPN?<br>"
                     "Gemini: Steit GEMINI_API_KEY i dr .env?<br><small>Gnau: ",
                     "Lokal: Läuft Ollama (Lama-Symbol in der Taskleiste)?<br>"
                     "FHNW: Stehen OPENAI_API_KEY und OPENAI_BASE_URL in der .env? Bist du im FHNW-Netz oder im VPN?<br>"
                     "Gemini: Steht GEMINI_API_KEY in der .env?<br><small>Genau: ")
                   + html.escape(str(fehler))[:300] + "</small>")

        if ergebnis is not None:   # Antwort merken, damit sie auch nach dem Sprachwechsel stehen bleibt
            st.session_state["resultat"] = {"foto": foto_id, "ergebnis": ergebnis, "wahl": objekt_wahl, "boden": grund}

    # ---- Urteil anzeigen (bleibt stehen, bis ein anderes Foto drin ist oder «Merci» gedrückt wird) ----
    gespeichert = st.session_state.get("resultat")
    if foto is not None and gespeichert is not None and gespeichert["foto"] == foto_id:
        ergebnis = dict(gespeichert["ergebnis"])   # Kopie, weil regeln_pruefen die Antwort ändert
        wahl = gespeichert["wahl"]
        hinweise = regeln_pruefen(ergebnis, gespeichert.get("boden", "weiss nid"))   # Programm-Regeln (Lage, Unterstand, Mauern …)
        objekt = OBJEKT_NAME.get(ergebnis["objektart"], ergebnis["objektart"])
        objekte = objekte_liste(ergebnis)   # alle Einzelobjekte, die das Modell auf dem Foto gesehen hat
        objekte_text = ", ".join(html.escape(OBJEKT_ANZEIGE.get(o, o)) for o in objekte)

        # Text vom Modell mit html.escape sicher ins HTML einfügen.
        # Seitenzahl u Fahrzüg stöh nume i dr Begründig, wenn's für e Entscheid wichtig isch.
        text = ('<i>' + t('Aagluegt: ', 'Angeschaut: ') + html.escape(ergebnis.get("beurteiltes_objekt", "?")) + '</i><br>'
                + '<b>' + objekt + '</b> · ' + html.escape(ergebnis["begruendung"]))
        for hinweis in hinweise:
            text = text + '<br><span style="color:#C0392B">' + hinweis + '</span>'
        if wahl != "alle" and mehrere_objektarten(objekte):   # bestimmte Objektart gewählt: die anderen nur nennen
            text = text + '<br>' + t('Uf em Föteli si no anderi Objekt: ', 'Auf dem Foto sind noch andere Objekte: ') + objekte_text

        # Objekte verschiedener Objektarten und «Aus» gewählt: kein Urteil, sondern nachfragen, welches gemeint ist
        if wahl == "alle" and mehrere_objektarten(objekte):
            meldig(t("Ds Urteil", "Das Urteil"), "?", "#E8A317",
                   t("Da si mehreri Objekt druf!", "Mehrere Objekte entdeckt!"),
                   t("Uf däm Föteli ha-n-i ", "Auf diesem Foto habe ich ") + objekte_text
                   + t(" gfunde. Wäu obe bi «Was wei mer aaluege?» us, weles i söu beurteile, u drück nomau «Muess das dri?».",
                       " gefunden. Wähle oben bei «Was wollen wir untersuchen?», welches ich beurteilen soll, "
                       "und drücke nochmals «Prüfen!»."))
        # Dropdown-Auswahl: Hat das Modell die gewählte Objektart nicht gefunden, klar sagen
        elif wahl != "alle" and ergebnis["objektart"] not in erlaubte_arten(wahl)[:-1]:
            meldig(t("Ds Urteil", "Das Urteil"), "?", "#E8A317",
                   t("Kei ", "Kein ") + OBJEKT_NAME[wahl] + t(" gfunde.", " gefunden."),
                   text + t("<br>Tipp: Mach es Föteli, wo dr ", "<br>Tipp: Mach ein Foto, auf dem der ")
                   + OBJEKT_NAME[wahl] + t(" i dr Mitti u ganz druf isch.", " in der Mitte und ganz drauf ist."))
        elif ergebnis["erfassen"] == "ja":
            meldig(t("Ds Urteil", "Das Urteil"), "✓", "#2FA82F", t("Ja, das muess dri!", "Ja, das muss erfasst werden!"), text)
        elif ergebnis["erfassen"] == "nein":
            meldig(t("Ds Urteil", "Das Urteil"), "✕", "#E0482B", t("Nei, das muess nid dri.", "Nein, das muss nicht erfasst werden."), text)
        elif ergebnis["erfassen"] == "abklaeren":
            meldig(t("Ds Urteil", "Das Urteil"), "!", "#E8A317", t("Hmm, das müesst me abkläre.", "Hmm, das müsste man abklären."), text)


# ---------------- Tab 2: Uswärtig (Dashboard) ----------------
with tab_ergebnisse:
    st.html('<div class="xp-wordart">' + t("Uswärtig", "Auswertung") + '</div>')   # WordArt im Windows-XP-Stil (stil.css)

    # Welche Bilder? Die Bilder aus den PDFs oder Jimmys eigene Fotos
    bildsatz = st.radio(
        t("Weli Föteli?", "Welche Fotos?"),
        [t("Bilder us de PDFs", "Bilder aus den PDFs"), t("Jimmys eigeti Föteli", "Jimmys eigene Fotos")],
        horizontal=True,
    )
    eigene_fotos = bildsatz == t("Jimmys eigeti Föteli", "Jimmys eigene Fotos")

    # Antwort-Datei -> (Name in der Tabelle, wo das Modell läuft, mit Regeln?)
    if eigene_fotos:
        DATEIEN = {
            "antworten_test_v1.csv": (MODELL + ", " + t("ohni Regle", "ohne Regeln"), "Google-Cloud", t("nei", "nein")),
            "antworten_test_v2_runde2.csv": (MODELL + ", " + t("mit Regle", "mit Regeln"), "Google-Cloud", "ja"),
            "antworten_test_fhnw.csv": ("dsv41-flash", "FHNW-Server", "ja"),
            "antworten_test_gemma3_27b.csv": ("gemma3:27b", "Google Colab", "ja"),
        }
    else:
        DATEIEN = {
            "antworten_v1.csv": (MODELL + ", " + t("ohni Regle", "ohne Regeln"), "Google-Cloud", t("nei", "nein")),
            "antworten_v2_runde2.csv": (MODELL + ", " + t("mit Regle", "mit Regeln"), "Google-Cloud", "ja"),
            "antworten_fhnw.csv": ("GLM-5.3-Flash", "FHNW-Server", "ja"),
            "antworten_fhnw_dsv41.csv": ("dsv41-flash", "FHNW-Server", "ja"),
            "antworten_lokal.csv": ("gemma3:4b", t("Laptop", "Laptop"), "ja"),
            "antworten_gemma3_12b.csv": ("gemma3:12b", "Google Colab", "ja"),
            "antworten_gemma3_27b.csv": ("gemma3:27b", "Google Colab", "ja"),
        }

    # Labels: nur die Bilder des gewählten Bildsatzes, ohne «weg»-Bilder
    labels = []
    for label in lade("labels.csv"):
        if (label["quelle"] == "eigen") == eigene_fotos and label["erfassen"] != "":
            labels.append(label)

    # Alle vorhandenen Antwort-Dateien laden und auswerten
    tabelle = []
    for datei in DATEIEN:
        name, wo, regeln = DATEIEN[datei]
        try:
            antworten = {}
            for zeile in lade(datei):
                antworten[zeile["datei"]] = zeile
        except FileNotFoundError:
            continue   # diese Variante ist noch nicht gelaufen
        prozente, anzahlen = auswerten(antworten, labels)
        tabelle.append({
            "Modell": name,
            t("Louft uf", "Läuft auf"): wo,
            t("Regle", "Regeln"): regeln,
            t("Richtig entschide", "Richtig entschieden"): prozente["Richtig entschide"],
            "Ja erkannt": prozente["Ja-Fäll erkannt"],
            t("Nei erkannt", "Nein erkannt"): prozente["Nei-Fäll erkannt"],
            t("Gsamt", "Gesamt"): prozente["Gsamt"],
        })

    # Beste zuerst
    tabelle = sorted(tabelle, key=lambda zeile: zeile[t("Gsamt", "Gesamt")], reverse=True)

    # Laufschrift mit dem besten Modell
    if len(tabelle) > 0:
        bestes = tabelle[0]
        st.html('<div class="xp-ticker"><span>+++ ' + bestes["Modell"] + t(" isch uf Platz 1 mit ", " ist auf Platz 1 mit ")
                + prozent_text(bestes[t("Gsamt", "Gesamt")]) + " (" + urteil(bestes[t("Gsamt", "Gesamt")]) + ") +++ "
                + str(len(labels)) + t(" Föteli usgwärtet +++", " Fotos ausgewertet +++") + '</span></div>')

    st.caption(str(len(labels)) + t(" Föteli mit Label. Aui Zahle in Prozänt.", " Fotos mit Label. Alle Zahlen in Prozent."))
    st.dataframe(tabelle, hide_index=True, width="stretch")

    st.markdown(t(
        "**Gsamt** = Mittu us «Ja erkannt» u «Nei erkannt». So gwinnt nid eifach es Modell, wo immer «ja» seit.",
        "**Gesamt** = Mittelwert aus «Ja erkannt» und «Nein erkannt». So gewinnt nicht einfach ein Modell, das immer «ja» sagt."))

    # Grüner Ladebalken pro Modell (Aussehen aus stil.css)
    balken_html = '<div class="xp-liste">'
    for zeile in tabelle:
        prozent = zeile[t("Gsamt", "Gesamt")]
        balken_html = (balken_html + '<div class="xp-zile" style="grid-template-columns: 1fr 2fr 60px"><span><b>' + zeile["Modell"] + '</b></span>'
                       + '<span><span class="xp-balke"><i style="width:' + str(prozent) + '%"></i></span></span>'
                       + '<span><b>' + prozent_text(prozent) + '</b></span></div>')
    st.html(balken_html + '</div>')
