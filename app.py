import streamlit as st
import pandas as pd
import penaltyblog as pb
import numpy as np
from scipy.stats import poisson
from datetime import datetime
from strikerapi import Client, APIError
import json

# --- CALCOLO DINAMICO DELLA STAGIONE ---
anno_corrente = datetime.now().year
stagione_striker = "2025" 
codice_football_data = f"{str(anno_corrente)[-2:]}{str(anno_corrente+1)[-2:]}"

st.set_page_config(page_title="Calcio Betting Model 2026", page_icon="⚽", layout="wide")

# --- BARRA LATERALE (SIDEBAR) ---
st.sidebar.header("⚙️ Impostazioni API")
api_key = st.sidebar.text_input("StrikerAPI Key", type="password", help="Inserisci la chiave gratuita di StrikerAPI.")
st.sidebar.info("Se non hai la chiave, registrati su strikerapi.com/signup (500 crediti gratis).")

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

# --- DATI MODELLO (Gol, Angoli, Cartellini) ---
@st.cache_data
def carica_dati_modello(lega_fd, stagione_codice):
    stagione_prec = f"{int(stagione_codice[:2])-1:02d}{int(stagione_codice[2:])-1:02d}"
    url_corrente = f"https://www.football-data.co.uk/mmz4281/{stagione_codice}/{lega_fd}.csv"
    url_precedente = f"https://www.football-data.co.uk/mmz4281/{stagione_prec}/{lega_fd}.csv"
    try:
        df_corrente = pd.read_csv(url_corrente)
        df_precedente = pd.read_csv(url_precedente)
        df_corrente = df_corrente.fillna(0)
        df_precedente = df_precedente.fillna(0)
        data = pd.concat([df_precedente, df_corrente], ignore_index=True)
    except:
        data = pd.read_csv(url_precedente).fillna(0)
    return data

@st.cache_resource
def allena_modello(data):
    df_pulito = data.dropna(subset=["FTHG", "FTAG"])
    model = pb.models.DixonColesGoalModel(
        goals_home=df_pulito["FTHG"], goals_away=df_pulito["FTAG"],
        teams_home=df_pulito["HomeTeam"], teams_away=df_pulito["AwayTeam"],
    )
    model.fit()
    return model

# --- FUNZIONI PER STRIKERAPI ---
@st.cache_data(show_spinner=False, ttl=43200) # Cache di 12 ore per il calendario
def get_calendario(api_key, lega_striker):
    if not api_key: return "ERRORE: API Key mancante."
    try:
        client = Client(api_key=api_key)
        schedule = client.get_schedule(league=lega_striker)
        matches = []
        for game in schedule.get("games", []):
            matches.append({
                "game_id": game.get("game_id"),
                "home": game.get("home_team", {}).get("name", "N/D"),
                "away": game.get("away_team", {}).get("name", "N/D"),
                "date": game.get("scheduled_start", "N/D"),
                "status": game.get("status", "N/D")
            })
        return pd.DataFrame(matches)
    except Exception as e:
        return f"ERRORE: {e}"

# Cache di 24 ore per le previsioni dei giocatori
@st.cache_data(show_spinner=False, ttl=86400) 
def get_player_shots_props(api_key, game_id, lega_striker):
    if not api_key: return "ERRORE: API Key mancante."
    try:
        client = Client(api_key=api_key)
        
        # Facciamo SOLO DUE chiamate per risparmiare: Tiri e Tiri in Porta
        shots = client.get_prop_probabilities(game_id=game_id, market="player_shots", league=lega_striker)
        shots_on_target = client.get_prop_probabilities(game_id=game_id, market="player_shots_on_target", league=lega_striker)
        
        return {"shots": shots, "shots_on_target": shots_on_target}
    except APIError as e:
        return f"ERRORE API: {e.message}"
    except Exception as e:
        return f"ERRORE: {e}"

def estrai_probabilita(props_data, mercato_nome):
    """Estrae la probabilità fair per la linea Over 0.5, se disponibile."""
    risultati = []
    if "props" not in props_data:
        return pd.DataFrame()
        
    for prop in props_data["props"]:
        # Cerchiamo la linea Over 0.5
        for line in prop.get("lines", []):
            if line.get("line") == 0.5: # Prendiamo solo Over 0.5
                fair_prob = None
                # Gestiamo sia se 'over' è un dizionario che un valore diretto
                if isinstance(line.get("over"), dict):
                    fair_prob = line["over"].get("fair_prob")
                elif isinstance(line.get("over"), (int, float)):
                    fair_prob = line["over"]
                
                if fair_prob is not None:
                    risultati.append({
                        "Giocatore": prop.get("player_name", "Sconosciuto"),
                        "Squadra": prop.get("team_name", "Sconosciuta"),
                        f"Prob. {mercato_nome} (Over 0.5)": f"{fair_prob:.1%}"
                    })
    return pd.DataFrame(risultati)

# --- INTERFACCIA PRINCIPALE ---
st.title(f"⚽ Pronostici Calcio Avanzati (Stagione {stagione_striker})")
st.write(f"Stai analizzando: **{campionato}**")

with st.spinner("Caricamento dati e addestramento del modello..."):
    data = carica_dati_modello(codice_lega_fd, codice_football_data)
    model = allena_modello(data)

# --- SEZIONE CALENDARIO ---
st.header("📅 Calendario Partite")
if st.button("Carica Calendario (Costo: 2 crediti)"):
    with st.spinner("Download calendario..."):
        df_cal = get_calendario(api_key, nome_lega_striker)
        if isinstance(df_cal, str):
            st.error(df_cal)
        else:
            st.session_state.df_cal = df_cal
            st.success("✅ Calendario caricato!")

if "df_cal" in st.session_state and not isinstance(st.session_state.df_cal, str):
    df_cal = st.session_state.df_cal
    opzioni_partite = df_cal.apply(lambda row: f"{row['home']} vs {row['away']} ({row['date'][:10]})", axis=1).tolist()
    
    partita_selezionata = st.selectbox("Seleziona una partita", opzioni_partite)
    
    if partita_selezionata:
        idx = opzioni_partite.index(partita_selezionata)
        game_id = df_cal.iloc[idx]['game_id']
        
        st.info(f"Partita selezionata: **{partita_selezionata}** (ID: {game_id})")
        
        # --- SEZIONE PREVISIONI GIOCATORI ---
        st.header("👤 Probabilità Tiri e Tiri in Porta")
        st.write("Clicca per caricare le probabilità esatte per questa partita (Costo: 20 crediti). I dati vengono salvati in memoria per 24 ore.")
        
        if st.button("Carica Probabilità Tiri (Costo: 20 crediti)"):
            with st.spinner("Download dati da StrikerAPI..."):
                props = get_player_shots_props(api_key, game_id, nome_lega_striker)
                
                if isinstance(props, str):
                    st.error(props)
                else:
                    # Tabella Tiri Totali
                    st.subheader("🎯 Tiri Totali (Over 0.5)")
                    df_tiri = estrai_probabilita(props.get("shots", {}), "Tiro")
                    if not df_tiri.empty:
                        st.dataframe(df_tiri.sort_values(by="Prob. Tiro (Over 0.5)", ascending=False), use_container_width=True, hide_index=True)
                    else:
                        st.warning("Nessun dato sui tiri trovato per questa partita.")
                    
                    st.divider()
                    
                    # Tabella Tiri in Porta
                    st.subheader("🎯 Tiri in Porta (Over 0.5)")
                    df_tiri_porta = estrai_probabilita(props.get("shots_on_target", {}), "Tiro in Porta")
                    if not df_tiri_porta.empty:
                        st.dataframe(df_tiri_porta.sort_values(by="Prob. Tiro in Porta (Over 0.5)", ascending=False), use_container_width=True, hide_index=True)
                    else:
                        st.warning("Nessun dato sui tiri in porta trovato per questa partita.")
