import streamlit as st
import pandas as pd
import penaltyblog as pb
import numpy as np
from scipy.stats import poisson
from datetime import datetime
from strikerapi import Client, APIError

# --- CALCOLO DINAMICO DELLA STAGIONE ---
anno_corrente = datetime.now().year
anno_inizio_stagione = anno_corrente if datetime.now().month >= 7 else anno_corrente - 1
stagione_striker = str(anno_inizio_stagione)
codice_football_data = f"{str(anno_inizio_stagione)[-2:]}{str(anno_inizio_stagione+1)[-2:]}"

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

# --- TRADUTTORE NOMI SQUADRE -> CODICI STRIKERAPI ---
# Qui mappiamo i nomi di football-data ai codici a 3 lettere di StrikerAPI
squadre_to_codice = {
    # Premier League
    "Arsenal": "ARS", "Aston Villa": "AVL", "Bournemouth": "BOU", "Brentford": "BRE",
    "Brighton": "BHA", "Chelsea": "CHE", "Crystal Palace": "CRY", "Everton": "EVE",
    "Fulham": "FUL", "Liverpool": "LIV", "Luton": "LUT", "Man City": "MCI",
    "Man United": "MUN", "Newcastle": "NEW", "Nott'm Forest": "NFO", 
    "Sheffield United": "SHU", "Tottenham": "TOT", "West Ham": "WHU", 
    "Wolves": "WOL", "Burnley": "BUR",
    # Serie A (Aggiunti i codici principali)
    "Inter": "INT", "Milan": "MIL", "Juventus": "JUV", "Napoli": "NAP",
    "Roma": "ROM", "Lazio": "LAZ", "Atalanta": "ATA", "Fiorentina": "FIO",
    # La Liga
    "Real Madrid": "RMA", "Barcelona": "BAR", "Atletico Madrid": "ATM",
    "Girona": "GIR", "Athletic Bilbao": "ATH", "Real Sociedad": "RSO",
    # Bundesliga
    "Bayern Munich": "FCB", "Dortmund": "BVB", "Leverkusen": "B04", "RB Leipzig": "RBL",
    # Ligue 1
    "Paris SG": "PSG", "Marseille": "OM", "Lyon": "OL", "Monaco": "ASM", "Lille": "LOSC"
}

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

# --- DATI GIOCATORI (StrikerAPI) ---
@st.cache_data(show_spinner=False)
def carica_stats_giocatori(api_key, lega_striker, stagione):
    if not api_key:
        return "ERRORE: Inserisci la tua API Key di StrikerAPI nella barra laterale."
    try:
        client = Client(api_key=api_key)
        
        # Tentiamo con la stagione corrente
        leaders_shots = client.get_leaders(stat="shots", league=lega_striker, season=stagione, per90=True, limit=50)
        
        # Se la stagione corrente è vuota, proviamo con quella precedente
        if not leaders_shots.get("leaders"):
            stagione_prec = str(int(stagione) - 1)
            leaders_shots = client.get_leaders(stat="shots", league=lega_striker, season=stagione_prec, per90=True, limit=50)
            leaders_goals = client.get_leaders(stat="goals", league=lega_striker, season=stagione_prec, per90=True, limit=50)
        else:
            leaders_goals = client.get_leaders(stat="goals", league=lega_striker, season=stagione, per90=True, limit=50)
            
        if not leaders_shots.get("leaders"):
            return "L'API non ha restituito alcun leader per tiri e gol (la stagione potrebbe non essere ancora iniziata)."

        def parse_leaders(leaders_data):
            data = []
            items = leaders_data.get("leaders", []) if isinstance(leaders_data, dict) else leaders_data
            for item in items:
                if not isinstance(item, dict): continue
                
                p_name = item.get('player_name')
                if not p_name and isinstance(item.get('player'), dict):
                    p_name = item['player'].get('name')
                elif not p_name:
                    p_name = item.get('player')
                    
                t_name = item.get('team_name')
                if not t_name and isinstance(item.get('team'), dict):
                    t_name = item['team'].get('name')
                elif not t_name:
                    t_name = item.get('team')
                    
                val = item.get('value', 0)
                data.append({'player_name': str(p_name), 'team_code': str(t_name), 'value': val})
            return pd.DataFrame(data)
        
        df_shots = parse_leaders(leaders_shots)
        df_goals = parse_leaders(leaders_goals)
        
        if df_shots.empty and df_goals.empty:
            return "L'API ha risposto ma i dati sono vuoti."

        df_merged = pd.merge(
            df_shots, df_goals,
            on=['player_name', 'team_code'],
            how='outer',
            suffixes=('_shots', '_goals')
        ).fillna(0)
        
        df_merged = df_merged.rename(columns={
            'player_name': 'Giocatore',
            'team_code': 'Codice Squadra',
            'value_shots': 'Tiri/90',
            'value_goals': 'Gol/90'
        })
        
        df_merged['Cartellini/90'] = 0.0 
        
        return df_merged[['Giocatore', 'Codice Squadra', 'Tiri/90', 'Gol/90', 'Cartellini/90']]
    except APIError as e:
        return f"ERRORE API: {e.message}"
    except Exception as e:
        return f"ERRORE: {e}"

def filtra_giocatori(df, squadra_casa, squadra_trasferta):
    if isinstance(df, str): return df
    
    # Convertiamo i nomi delle squadre nei codici a 3 lettere
    codice_casa = squadre_to_codice.get(squadra_casa, squadra_casa)
    codice_trasferta = squadre_to_codice.get(squadra_trasferta, squadra_trasferta)
    
    # Filtriamo usando i codici. (contains gestisce casi come "CHE/MNC")
    mask_casa = df['Codice Squadra'].str.contains(codice_casa, case=False, na=False)
    mask_trasferta = df['Codice Squadra'].str.contains(codice_trasferta, case=False, na=False)
    
    df_filtrato = df[mask_casa | mask_trasferta].copy()
    
    if df_filtrato.empty:
        # Mostriamo a schermo i codici se non trova nulla
        codici_presenti = df['Codice Squadra'].unique().tolist()
        return f"Nessun giocatore trovato. Cercavo i codici '{codice_casa}' e '{codice_trasferta}'. Codici presenti nell'API: {', '.join(codici_presenti[:15])}..."
        
    return df_filtrato.sort_values(by='Tiri/90', ascending=False)

# --- INTERFACCIA PRINCIPALE ---
st.title(f"⚽ Pronostici Calcio Avanzati ({anno_inizio_stagione}/{anno_inizio_stagione+1})")
st.write(f"Stai analizzando: **{campionato}**")

with st.spinner("Caricamento dati e addestramento del modello..."):
    data = carica_dati_modello(codice_lega_fd, codice_football_data)
    model = allena_modello(data)

squadre = sorted(data['HomeTeam'].unique())
col1, col2 = st.columns(2)
with col1:
    casa = st.selectbox("Squadra in Casa", squadre)
with col2:
    trasferta = st.selectbox("Squadra in Trasferta", squadre, index=1 if len(squadre)>1 else 0)

if "pred" not in st.session_state: st.session_state.pred = None
if "match" not in st.session_state: st.session_state.match = None

if st.button("Calcola Pronostico", type="primary"):
    if casa == trasferta: 
        st.error("Seleziona due squadre diverse!")
    else:
        st.session_state.pred = model.predict(casa, trasferta)
        st.session_state.match = (casa, trasferta)

if st.session_state.pred is not None:
    pred = st.session_state.pred
    casa_match, trasferta_match = st.session_state.match
    
    st.header(f"{casa_match} vs {trasferta_match}")
    
    # Sezione 1: Mercati Base
    st.subheader("1️⃣ Pronostico di Base")
    c1, c2, c3 = st.columns(3)
    c1.metric("Vittoria Casa (1)", f"{pred.home_win:.1%}")
    c2.metric("Pareggio (X)", f"{pred.draw:.1%}")
    c3.metric("Vittoria Trasferta (2)", f"{pred.away_win:.1%}")
    c4, c5 = st.columns(2)
    c4.metric("Over 2.5", f"{pred.total_goals('over', 2.5):.1%}")
    c5.metric("Gol (BTTS Sì)", f"{pred.btts_yes:.1%}")
    st.divider()
    
    # Sezione 2: Risultati Esatti
    st.subheader("🎯 Risultati Esatti più probabili")
    scores = []
    for h in range(5):
        for a in range(5):
            prob = pred.exact_score(h, a)
            scores.append({"Punteggio": f"{h}-{a}", "Probabilità": prob, "Quota Minima": 1/prob})
    df_scores = pd.DataFrame(scores).sort_values(by="Probabilità", ascending=False).head(5)
    styled_scores = df_scores.style.format({'Probabilità': '{:.1%}', 'Quota Minima': '{:.2f}'}).background_gradient(cmap="Greens", subset=['Probabilità'])
    st.dataframe(styled_scores, use_container_width=True, hide_index=True)
    p_top3 = df_scores['Probabilità'].head(3).sum()
    st.info(f"💡 **Consiglio Multipla:** Probabilità totale dei primi 3: **{p_top3:.1%}** (Quota minima: {1/p_top3:.2f}).")
    st.divider()
    
    # Sezione 3: Combo HT/FT
    st.subheader("🔄 Combo: Esito 1° Tempo / Esito Finale")
    lambda_home_ht = pred.home_goal_expectation * 0.45
    lambda_away_ht = pred.away_goal_expectation * 0.45
    lambda_home_st = pred.home_goal_expectation * 0.55
    lambda_away_st = pred.away_goal_expectation * 0.55
    combinazioni = []
    nomi_esiti = {"1": "Casa", "X": "Pareggio", "2": "Trasferta"}
    for h_ht in range(5):
        for a_ht in range(5):
            p_ht = poisson.pmf(h_ht, lambda_home_ht) * poisson.pmf(a_ht, lambda_away_ht)
            if p_ht < 0.0001: continue
            esito_ht = "1" if h_ht > a_ht else ("X" if h_ht == a_ht else "2")
            for h_st in range(5):
                for a_st in range(5):
                    p_st = poisson.pmf(h_st, lambda_home_st) * poisson.pmf(a_st, lambda_away_st)
                    if p_st < 0.0001: continue
                    ft_h, ft_a = h_ht + h_st, a_ht + a_st
                    esito_ft = "1" if ft_h > ft_a else ("X" if ft_h == ft_a else "2")
                    combinazioni.append({"Combo": f"{esito_ht}/{esito_ft}", "Probabilità": p_ht * p_st})
    df_combo = pd.DataFrame(combinazioni).groupby("Combo")["Probabilità"].sum().reset_index().sort_values(by="Probabilità", ascending=False)
    df_combo["Quota Minima"] = 1 / df_combo["Probabilità"]
    df_combo["Significato"] = df_combo["Combo"].apply(lambda x: f"1°T: {nomi_esiti[x.split('/')[0]]} -> Finale: {nomi_esiti[x.split('/')[1]]}")
    styled_combo = df_combo[["Combo", "Significato", "Probabilità", "Quota Minima"]].style.format({'Probabilità': '{:.1%}', 'Quota Minima': '{:.2f}'}).background_gradient(cmap="Oranges", subset=['Probabilità'])
    st.dataframe(styled_combo, use_container_width=True, hide_index=True)
    st.divider()
    
    # Sezione 4: Angoli e Cartellini
    col_angoli, col_cards = st.columns(2)
    with col_angoli:
        st.subheader("🚩 Angoli")
        avg_home_c = data[data['HomeTeam'] == casa_match]['HC'].replace(0, np.nan).mean()
        avg_away_c = data[data['AwayTeam'] == trasferta_match]['AC'].replace(0, np.nan).mean()
        if pd.isna(avg_home_c): avg_home_c = 5.5
        if pd.isna(avg_away_c): avg_away_c = 5.0
        lambda_c = avg_home_c + avg_away_c
        p_over_95 = 1 - poisson.cdf(9, lambda_c)
        p_over_105 = 1 - poisson.cdf(10, lambda_c)
        st.metric("Over 9.5", f"{p_over_95:.1%}", help=f"Quota: {1/p_over_95:.2f}")
        st.metric("Over 10.5", f"{p_over_105:.1%}", help=f"Quota: {1/p_over_105:.2f}")
    with col_cards:
        st.subheader("🟨 Cartellini")
        avg_home_cd = data[data['HomeTeam'] == casa_match]['HY'].replace(0, np.nan).mean()
        avg_away_cd = data[data['AwayTeam'] == trasferta_match]['AY'].replace(0, np.nan).mean()
        if pd.isna(avg_home_cd): avg_home_cd = 1.8
        if pd.isna(avg_away_cd): avg_away_cd = 2.0
        lambda_cd = avg_home_cd + avg_away_cd
        p_over_35 = 1 - poisson.cdf(3, lambda_cd)
        p_over_45 = 1 - poisson.cdf(4, lambda_cd)
        st.metric("Over 3.5", f"{p_over_35:.1%}", help=f"Quota: {1/p_over_35:.2f}")
        st.metric("Over 4.5", f"{p_over_45:.1%}", help=f"Quota: {1/p_over_45:.2f}")
    st.divider()
    
    # Sezione 5: Mercati Giocatori (StrikerAPI)
    st.subheader(f"👤 Mercati Giocatori (StrikerAPI)")
    if st.button("Carica Statistiche Giocatori"):
        with st.spinner(f"Download dati {campionato} da StrikerAPI..."):
            df_stats = carica_stats_giocatori(api_key, nome_lega_striker, stagione_striker)
            df_filtrato = filtra_giocatori(df_stats, casa_match, trasferta_match)
            
            if isinstance(df_filtrato, str):
                st.error(df_filtrato)
            else:
                st.success("✅ Dati caricati con successo!")
                # Rinominiamo la colonna del codice per non confondere
                df_filtrato = df_filtrato.rename(columns={'Codice Squadra': 'Squadra (Codice)'})
                st.dataframe(df_filtrato, use_container_width=True, hide_index=True)
                st.markdown("#### 🎯 Top 3 per Tiri / 90 min")
                top3 = df_filtrato.nlargest(3, 'Tiri/90')[['Giocatore', 'Squadra (Codice)', 'Tiri/90', 'Gol/90']]
                st.dataframe(top3, use_container_width=True, hide_index=True)
