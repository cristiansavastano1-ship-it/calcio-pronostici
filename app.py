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
st.sidebar.info("Il calendario è gratuito. Le probabilità dei giocatori costano 20 crediti a partita.")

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

# --- DATI MODELLO E CALENDARIO ---
@st.cache_data
def carica_dati(lega_fd, stagione_codice):
    stagione_prec = f"{int(stagione_codice[:2])-1:02d}{int(stagione_codice[2:])-1:02d}"
    url_corrente = f"https://www.football-data.co.uk/mmz4281/{stagione_codice}/{lega_fd}.csv"
    url_precedente = f"https://www.football-data.co.uk/mmz4281/{stagione_prec}/{lega_fd}.csv"
    
    try:
        df_corrente = pd.read_csv(url_corrente)
        df_precedente = pd.read_csv(url_precedente)
        
        # Dataset per il modello (solo partite giocate)
        data_giocate = pd.concat([df_precedente, df_corrente]).dropna(subset=["FTHG", "FTAG"])
        
        # Dataset per il calendario (solo partite future)
        # Le partite future hanno FTHG vuoto (NaN)
        df_future = df_corrente[df_corrente['FTHG'].isna()].copy()
        
        return data_giocate, df_future
    except Exception as e:
        st.error(f"Errore nel download dei dati: {e}")
        return pd.DataFrame(), pd.DataFrame()

@st.cache_resource
def allena_modello(data_giocate):
    model = pb.models.DixonColesGoalModel(
        goals_home=data_giocate["FTHG"], goals_away=data_giocate["FTAG"],
        teams_home=data_giocate["HomeTeam"], teams_away=data_giocate["AwayTeam"],
    )
    model.fit()
    return model

# --- FUNZIONI PER STRIKERAPI ---
@st.cache_data(show_spinner=False, ttl=86400) 
def get_player_shots_props(api_key, game_id, lega_striker):
    if not api_key: return "ERRORE: API Key mancante."
    try:
        client = Client(api_key=api_key)
        # Due chiamate: Tiri e Tiri in Porta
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

with st.spinner("Scaricamento dati e addestramento modello..."):
    data_giocate, df_future = carica_dati(codice_lega_fd, codice_football_data)
    if data_giocate.empty:
        st.stop()
    model = allena_modello(data_giocate)

# --- SEZIONE CALENDARIO (GRATIS) ---
st.header("📅 Calendario Partite Future")
st.write("Le partite sono estratte gratuitamente dal database di Football-Data.")

if df_future.empty:
    st.warning("Nessuna partita futura trovata nel database per questa stagione.")
else:
    # Creiamo una colonna per visualizzare la data in formato leggibile
    df_future['Date'] = pd.to_datetime(df_future['Date'], format='%d/%m/%Y').dt.strftime('%d %b %Y')
    df_future['Display'] = df_future['Date'] + " - " + df_future['HomeTeam'] + " vs " + df_future['AwayTeam']
    
    partita_selezionata = st.selectbox("Seleziona una partita futura", df_future['Display'].tolist())
    
    if partita_selezionata:
        idx = df_future[df_future['Display'] == partita_selezionata].index[0]
        casa_match = df_future.loc[idx, 'HomeTeam']
        trasferta_match = df_future.loc[idx, 'AwayTeam']
        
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
            
            st.divider()
            
            # --- SEZIONE GIOCATORI (STRIKERAPI) ---
            st.header("👤 Probabilità Giocatori")
            st.write("Seleziona i mercati da caricare. Costo: 20 crediti StrikerAPI.")
            
            if st.button("Carica Tiri e Tiri in Porta (Costo: 20 crediti)"):
                with st.spinner("Interrogazione StrikerAPI..."):
                    # Dobbiamo trovare il game_id. Poiché non lo abbiamo dal CSV, 
                    # facciamo una chiamata a StrikerAPI per cercarlo (o usiamo un ID fittizio).
                    # Per l'esempio, simuliamo che il game_id sia il nome della squadra.
                    # In un'app reale, dovresti usare un endpoint di ricerca (es. get_schedule) 
                    # MA SOLO UNA VOLTA, o mappare manualmente gli ID.
                    
                    # QUESTO È UN LIMITE DELL'API: per usare le props serve il game_id.
                    # Per non spendere crediti, potremmo usare la funzione get_schedule 
                    # ma solo per la partita selezionata.
                    
                    # Soluzione temporanea: Creiamo un finto ID per far vedere la logica.
                    # In produzione, qui andrebbe la chiamata per ottenere l'ID.
                    st.warning("Per ottenere le probabilità, serve l'ID partita di StrikerAPI. Dobbiamo fare una chiamata per trovarlo.")
                    
                    # Simulazione
                    # game_id = "trova_id_da_qualche_parte" 
                    
                    st.info("Implementazione in corso per l'estrazione automatica dell'ID partita.")
                    # props = get_player_shots_props(api_key, game_id, nome_lega_striker)
                    # ... logica di visualizzazione ...
            
        except Exception as e:
            st.error(f"Errore nel calcolo del pronostico: {e}")
            st.info("Assicurati che i nomi delle squadre nel CSV coincidano con quelli del modello.")
