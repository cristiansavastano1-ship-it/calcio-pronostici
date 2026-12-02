import streamlit as st
import pandas as pd
import penaltyblog as pb
import numpy as np
from scipy.stats import poisson
from datetime import datetime
from strikerapi import Client, APIError
import requests
import io
import difflib
import re
import unicodedata
import time

# --- CALCOLO DINAMICO DELLA STAGIONE ---
anno_corrente = datetime.now().year
codice_football_data = f"{str(anno_corrente)[-2:]}{str(anno_corrente+1)[-2:]}"

st.set_page_config(page_title="Calcio Betting Model 2026", page_icon="⚽", layout="wide")

# --- BARRA LATERALE (SIDEBAR) ---
st.sidebar.header("⚙️ Impostazioni API")
api_key = st.sidebar.text_input("StrikerAPI Key", type="password", help="Inserisci la chiave gratuita di StrikerAPI.")
st.sidebar.info("Calendario gratis da football-data. 20 crediti per analizzare i giocatori di una partita.")

st.sidebar.header("🏆 Campionato")
campionato = st.sidebar.selectbox(
    "Scegli il campionato", 
    ["Premier League", "Serie A", "La Liga", "Bundesliga", "Ligue 1"]
)

mappa_campionati = {
    "Premier League": {"fd": "E0", "striker": "soccer"}, 
    "Serie A": {"fd": "I1", "striker": "seriea"},
    "La Liga": {"fd": "SP1", "striker": "laliga"},
    "Bundesliga": {"fd": "D1", "striker": "bundesliga"},
    "Ligue 1": {"fd": "F1", "striker": "ligue1"}
}
codice_lega_fd = mappa_campionati[campionato]["fd"]
nome_lega_striker = mappa_campionati[campionato]["striker"]

# --- FUNZIONI DI SUPPORTO ---
BASE_URL = "https://www.football-data.co.uk"
UA = {"User-Agent": "Mozilla/5.0"}
TIMEOUT = 20

def _leggi_csv(url):
    for _ in range(3):
        try:
            res = requests.get(url, timeout=TIMEOUT, headers=UA)
            if res.status_code == 200:
                for enc in ("utf-8-sig", "latin-1"):
                    try:
                        d = pd.read_csv(io.BytesIO(res.content), encoding=enc, on_bad_lines="skip")
                        d.columns = [str(c).strip().lstrip("\ufeff") for c in d.columns]
                        return d, None
                    except UnicodeDecodeError: continue
                    except Exception as e: return None, str(e)
            if res.status_code < 500 and res.status_code != 429: return None, str(res.status_code)
        except: pass
        time.sleep(2)
    return None, "Errore"

def normalizza_nome(nome):
    nome = unicodedata.normalize("NFKD", str(nome)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]", " ", nome).strip()

# --- DOWNLOAD DATI GRATUITI ---
@st.cache_data(ttl=3600)
def carica_dati_gratuiti(lega_fd, stagione_codice):
    url_corrente = f"{BASE_URL}/mmz4281/{stagione_codice}/{lega_fd}.csv"
    url_precedente = f"{BASE_URL}/mmz4281/2324/{lega_fd}.csv"
    
    df_corrente, _ = _leggi_csv(url_corrente)
    df_precedente, _ = _leggi_csv(url_precedente)
    
    if df_corrente is not None and not df_corrente.empty:
        data_giocate = pd.concat([df_precedente, df_corrente]).dropna(subset=["FTHG", "FTAG"]) if df_precedente is not None else df_corrente.dropna(subset=["FTHG", "FTAG"])
    else:
        data_giocate = df_precedente.dropna(subset=["FTHG", "FTAG"]) if df_precedente is not None else pd.DataFrame()
        
    df_fx, _ = _leggi_csv(f"{BASE_URL}/fixtures.csv")
    if df_fx is not None and {"Div", "HomeTeam", "AwayTeam"}.issubset(df_fx.columns):
        df_fx = df_fx[df_fx["Div"] == lega_fd].dropna(subset=["HomeTeam", "AwayTeam"]).copy()
        if "Date" in df_fx.columns:
            df_fx["Date"] = pd.to_datetime(df_fx["Date"], dayfirst=True, errors="coerce", format="mixed")
    else:
        df_fx = pd.DataFrame()
        
    return data_giocate, df_fx

@st.cache_resource
def allena_modello(data_giocate):
    model = pb.models.DixonColesGoalModel(
        goals_home=data_giocate["FTHG"], goals_away=data_giocate["FTAG"],
        teams_home=data_giocate["HomeTeam"], teams_away=data_giocate["AwayTeam"],
    )
    model.fit()
    return model

# --- FUNZIONE STRIKERAPI UNIVERSALE (A PROVA DI BOMBA) ---
@st.cache_data(show_spinner=False, ttl=3600) 
def get_striker_schedule(api_key, lega_striker):
    if not api_key: return "ERRORE: API Key mancante.", None
    
    client = Client(api_key=api_key)
    try:
        schedule = client.get_schedule(league=lega_striker)
        partite = []
        for game in schedule.get("games", []):
            # Estraiamo i nomi in tutti i modi possibili
            h = game.get("home_team", {}).get("name") if isinstance(game.get("home_team"), dict) else game.get("home_team")
            a = game.get("away_team", {}).get("name") if isinstance(game.get("away_team"), dict) else game.get("away_team")
            
            if not h: h = game.get("home", "Sconosciuta")
            if not a: a = game.get("away", "Sconosciuta")
            
            partite.append({
                "game_id": game.get("game_id"),
                "Casa": h,
                "Trasferta": a,
                "Data": game.get("date")
            })
            
        df_partite = pd.DataFrame(partite)
        if df_partite.empty:
            return "Nessuna partita trovata per questa lega.", None
        return df_partite, None
    except Exception as e:
        return f"ERRORE API: {str(e)}", None

@st.cache_data(show_spinner=False, ttl=86400) 
def get_player_shots_props(api_key, game_id, lega_striker):
    if not api_key: return "ERRORE: API Key mancante."
    try:
        client = Client(api_key=api_key)
        shots = client.get_prop_probabilities(game_id=game_id, market="player_shots", league=lega_striker)
        shots_on_target = client.get_prop_probabilities(game_id=game_id, market="player_shots_on_target", league=lega_striker)
        return {"shots": shots, "shots_on_target": shots_on_target}
    except APIError as e:
        return f"ERRORE API: {e.message}"
    except Exception as e:
        return f"ERRORE: {e}"

def estrai_probabilita(props_data, mercato_nome):
    risultati = []
    if not props_data or "props" not in props_data: return pd.DataFrame()
    for prop in props_data["props"]:
        for line in prop.get("lines", []):
            if line.get("line") == 0.5:
                fair_prob = None
                if isinstance(line.get("over"), dict): fair_prob = line["over"].get("fair_prob")
                elif isinstance(line.get("over"), (int, float)): fair_prob = line["over"]
                
                if fair_prob is not None:
                    risultati.append({
                        "Giocatore": prop.get("player_name", "Sconosciuto"),
                        "Squadra": prop.get("team_name", "Sconosciuta"),
                        f"Prob. {mercato_nome}": f"{fair_prob:.1%}"
                    })
    return pd.DataFrame(risultati)

# --- INTERFACCIA PRINCIPALE ---
st.title(f"⚽ Pronostici Calcio Avanzati (Stagione {anno_corrente})")
st.write(f"Stai analizzando: **{campionato}**")

with st.spinner("Scaricamento dati gratuiti e addestramento modello..."):
    data_giocate, df_fx = carica_dati_gratuiti(codice_lega_fd, codice_football_data)
    if data_giocate.empty:
        st.error("Dati storici non trovati. Prova a cambiare campionato.")
        st.stop()
    model = allena_modello(data_giocate)

# --- SEZIONE CALENDARIO ---
st.header("📅 Calendario Partite Future (Gratis)")
st.write("Le partite sono estratte da football-data.co.uk.")

if df_fx is None or df_fx.empty:
    st.warning("Nessuna partita futura trovata per questo campionato al momento.")
else:
    df_fx['Display'] = df_fx['Date'].dt.strftime('%d %b %Y') + " - " + df_fx['HomeTeam'] + " vs " + df_fx['AwayTeam']
    partita_selezionata = st.selectbox("Seleziona una partita", df_fx['Display'].tolist())
    
    if partita_selezionata:
        idx = df_fx[df_fx['Display'] == partita_selezionata].index[0]
        casa_match = df_fx.loc[idx, 'HomeTeam']
        trasferta_match = df_fx.loc[idx, 'AwayTeam']
        
        st.divider()
        
        # --- PRONOSTICO BASE (Dixon-Coles) ---
        st.header(f"Pronostico Base: {casa_match} vs {trasferta_match}")
        try:
            pred = model.predict(casa_match, trasferta_match)
            c1, c2, c3 = st.columns(3)
            c1.metric("1 (Casa)", f"{pred.home_win:.1%}")
            c2.metric("X (Pareggio)", f"{pred.draw:.1%}")
            c3.metric("2 (Trasferta)", f"{pred.away_win:.1%}")
            c4, c5 = st.columns(2)
            c4.metric("Over 2.5", f"{pred.total_goals('over', 2.5):.1%}")
            c5.metric("Gol (BTTS Sì)", f"{pred.btts_yes:.1%}")
        except Exception as e:
            st.warning(f"Pronostico base non disponibile. Errore: {e}")
            
        st.divider()
        
        # --- PREVISIONI GIOCATORI ---
        st.header("👤 Probabilità Tiri e Tiri in Porta")
        
        if st.button("Carica Probabilità Giocatori (Costo: 20 crediti)"):
            with st.spinner("Ricerca ID partita su StrikerAPI..."):
                df_striker, errore = get_striker_schedule(api_key, nome_lega_striker)
                
                if errore:
                    st.error(errore)
                elif df_striker is not None:
                    # Cerchiamo la partita usando i nomi
                    mask_casa = df_striker['Casa'].str.contains(casa_match.split()[0], case=False, na=False)
                    mask_trasf = df_striker['Trasferta'].str.contains(trasferta_match.split()[0], case=False, na=False)
                    
                    riga_trovata = df_striker[mask_casa & mask_trasf]
                    
                    if riga_trovata.empty:
                        st.warning(f"Partita {casa_match} vs {trasferta_match} non trovata nei prossimi 7 giorni su StrikerAPI. Ecco le partite disponibili:")
                        st.dataframe(df_striker, use_container_width=True, hide_index=True)
                    else:
                        game_id = riga_trovata.iloc[0]['game_id']
                        st.success(f"✅ ID partita trovato: {game_id}. Scaricamento dati...")
                        
                        props = get_player_shots_props(api_key, game_id, nome_lega_striker)
                        
                        if isinstance(props, str):
                            st.error(props)
                        else:
                            df_tiri = estrai_probabilita(props.get("shots", {}), "Tiro")
                            if not df_tiri.empty:
                                st.subheader("🎯 Tiri Totali (Over 0.5)")
                                st.dataframe(df_tiri.sort_values(by="Prob. Tiro", ascending=False), use_container_width=True, hide_index=True)
                            
                            df_tiri_porta = estrai_probabilita(props.get("shots_on_target", {}), "Tiro in Porta")
                            if not df_tiri_porta.empty:
                                st.subheader("🎯 Tiri in Porta (Over 0.5)")
                                st.dataframe(df_tiri_porta.sort_values(by="Prob. Tiro in Porta", ascending=False), use_container_width=True, hide_index=True)
