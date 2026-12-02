import streamlit as st
import pandas as pd
import penaltyblog as pb
import numpy as np
from scipy.stats import poisson
from datetime import datetime, timedelta
from strikerapi import Client, APIError
import requests
import io
import difflib
import re
import unicodedata
import time

# --- CALCOLO DINAMICO DELLA STAGIONE ---
anno_corrente = datetime.now().year
stagione_striker = "2025" 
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

# --- TRADUTTORE NOMI SQUADRE -> CODICI STRIKERAPI ---
squadre_to_codice = {
    "Arsenal": "ARS", "Aston Villa": "AVL", "Bournemouth": "BOU", "Brentford": "BRE",
    "Brighton": "BHA", "Chelsea": "CHE", "Crystal Palace": "CRY", "Everton": "EVE",
    "Fulham": "FUL", "Liverpool": "LIV", "Luton": "LUT", "Man City": "MCI",
    "Man United": "MUN", "Newcastle": "NEW", "Nott'm Forest": "NFO", 
    "Sheffield United": "SHU", "Tottenham": "TOT", "West Ham": "WHU", 
    "Wolves": "WOL", "Burnley": "BUR",
    "Inter": "INT", "Milan": "MIL", "Juventus": "JUV", "Napoli": "NAP",
    "Roma": "ROM", "Lazio": "LAZ", "Atalanta": "ATA", "Fiorentina": "FIO",
    "Real Madrid": "RMA", "Barcelona": "BAR", "Atletico Madrid": "ATM",
    "Girona": "GIR", "Athletic Bilbao": "ATH", "Real Sociedad": "RSO",
    "Bayern Munich": "FCB", "Dortmund": "BVB", "Leverkusen": "B04", "RB Leipzig": "RBL",
    "Paris SG": "PSG", "Marseille": "OM", "Lyon": "OL", "Monaco": "ASM", "Lille": "LOSC"
}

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

def match_nomi(nome_fd, lista_nomi_striker):
    nome_fd_norm = normalizza_nome(nome_fd)
    migliore, punteggio_max = nome_fd, 0.0
    for nome_s in lista_nomi_striker:
        nome_s_norm = normalizza_nome(nome_s)
        punteggio = difflib.SequenceMatcher(None, nome_fd_norm, nome_s_norm).ratio()
        if nome_fd_norm in nome_s_norm or nome_s_norm in nome_fd_norm:
            punteggio += 0.2 
        if punteggio > punteggio_max:
            migliore, punteggio_max = nome_s, punteggio
    return migliore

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

# --- FUNZIONI STRIKERAPI ---
# Abbassata la cache a 1 ora e rimosso il try/except che nascondeva l'errore
@st.cache_data(show_spinner=False, ttl=3600) 
def get_striker_schedule(api_key, lega_striker):
    if not api_key: return "ERRORE: API Key mancante."
    
    client = Client(api_key=api_key)
    try:
        # AGGIUNTO season="2025"
        schedule = client.get_schedule(league=lega_striker, season="2025")
        mappatura = {}
        for game in schedule.get("games", []):
            home = game.get("home_team", {}).get("name", "")
            away = game.get("away_team", {}).get("name", "")
            gid = game.get("game_id")
            if home and away and gid:
                mappatura[f"{home}_{away}"] = gid
        
        if not mappatura:
            return f"Nessuna partita trovata per {lega_striker}. Risposta API: {str(schedule)[:100]}..."
            
        return mappatura
    except Exception as e:
        return f"ERRORE API SCHEDULE: {str(e)}"

@st.cache_data(show_spinner=False, ttl=86400) 
def get_player_shots_props(api_key, game_id, lega_striker):
    if not api_key: return "ERRORE: API Key mancante."
    try:
        client = Client(api_key=api_key)
        shots = client.get_prop_probabilities(game_id=game_id, market="player_shots", league=lega_striker, season="2025")
        shots_on_target = client.get_prop_probabilities(game_id=game_id, market="player_shots_on_target", league=lega_striker, season="2025")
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
            with st.spinner("Ricerca ID partita su StrikerAPI e download dati..."):
                mappa_game_id = get_striker_schedule(api_key, nome_lega_striker)
                
                if isinstance(mappa_game_id, str):
                    st.error(mappa_game_id)
                else:
                    chiavi_striker = list(mappa_game_id.keys())
                    
                    nome_casa_striker = match_nomi(casa_match, [k.split('_')[0] for k in chiavi_striker])
                    nome_trasf_striker = match_nomi(trasferta_match, [k.split('_')[1] for k in chiavi_striker])
                    
                    chiave_cercata = f"{nome_casa_striker}_{nome_trasf_striker}"
                    game_id = mappa_game_id.get(chiave_cercata)
                    
                    if not game_id:
                        cod_casa = squadre_to_codice.get(casa_match, casa_match)
                        cod_trasf = squadre_to_codice.get(trasferta_match, trasferta_match)
                        chiave_codici = f"{cod_casa}_{cod_trasf}"
                        game_id = mappa_game_id.get(chiave_codici)
                        
                    if not game_id:
                        st.error(f"Partita non trovata su StrikerAPI. (Cercato: {chiave_cercata} o {cod_casa}_{cod_trasf}). Prova a controllare se l'API ha nomi diversi.")
                    else:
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
