"""Caso #3 - Antecipação de Hipoglicemia com Monitorização Contínua da Glicose

Pergunta: a trajetória recente da glicose antecipa melhor uma hipoglicemia
(< 70 mg/dL) daqui a 30 minutos do que apenas a glicose atual?

Execução : python main.py
Entrada  : data/dados_cgm.csv
Saídas   : outputs/

"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent
CAMINHO_DADOS = RAIZ / "data" / "dados_cgm.csv"
PASTA_OUTPUTS = RAIZ / "outputs"

COLUNAS_OBRIGATORIAS = ["doente_id", "timestamp", "glicose_mg_dl"]
FREQ = "5min"
PASSO_MIN = 5
HORIZONTE_MIN = 30
HORIZONTE_POS = HORIZONTE_MIN // PASSO_MIN  # 6 posições na grelha de 5 min
LIMIAR_HIPO = 70  # mg/dL
MAX_POSICOES_INTERPOLAVEIS = 3  # lacunas de até 15 min (3 posições em falta)
JANELA_MIN_PERIODOS = 3  # janela de 15 min = 3 pontos de 5 min, todos válidos
EWM_SPAN = 6  # ~30 min de memória; só usa passado e presente
FRACAO_TREINO = 0.70  # divisão temporal por doente
RANDOM_STATE = 42

FEATURES_BASAL = ["glicose_atual"]
FEATURES_TEMPORAIS = [
    "glicose_atual",
    "glicose_lag_5min",
    "glicose_lag_10min",
    "glicose_lag_15min",
    "delta_5min",
    "media_movel_15min",
    "desvio_padrao_movel_15min",
]
TARGET = "hipoglicemia_30min"


class ErroPipeline(Exception):
    """Erro estrutural do pipeline, com mensagem compreensível."""


def _titulo(texto: str) -> list[str]:
    return ["", texto, "-" * 60]


# ---------------------------------------------------------------------------
# Conversão temporal e auditoria inicial
# ---------------------------------------------------------------------------

def carregar_dados(caminho: Path = CAMINHO_DADOS) -> pd.DataFrame:
    """Lê o CSV original sem alterar valores."""
    if not caminho.exists():
        raise ErroPipeline(f"Ficheiro de dados não encontrado: {caminho}")
    # utf-8-sig: o ficheiro tem BOM, que contaminaria o nome da 1.ª coluna.
    df = pd.read_csv(caminho, encoding="utf-8-sig")
    em_falta = [c for c in COLUNAS_OBRIGATORIAS if c not in df.columns]
    if em_falta:
        raise ErroPipeline(f"Colunas obrigatórias ausentes: {em_falta}")
    if df.empty:
        raise ErroPipeline("O ficheiro de dados está vazio.")
    return df


def validar_timestamps(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Converte 'timestamp' para datetime e quantifica inválidos

    Tem de preceder qualquer ordenação: ordenar texto ordena caracteres,
    não instantes. errors="coerce" permite contar os NaT em vez de rebentar.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    n_invalidos = int(df["timestamp"].isna().sum())
    if n_invalidos > 0:
        # Sem instante não há posição temporal: não se descartam linhas
        # em silêncio.
        raise ErroPipeline(
            f"{n_invalidos} timestamps não convertíveis (NaT). "
            "Investigar antes de continuar."
        )
    if df["glicose_mg_dl"].isna().any():
        raise ErroPipeline("Existem valores de glicose em falta no ficheiro.")
    # Texto na coluna da glicose faria rebentar comparações mais à frente
    # com um traceback; aqui pára-se com uma mensagem compreensível.
    glicose = pd.to_numeric(df["glicose_mg_dl"], errors="coerce")
    n_nao_numericos = int(glicose.isna().sum())
    if n_nao_numericos > 0:
        raise ErroPipeline(
            f"{n_nao_numericos} valores de glicose não numéricos. "
            "Investigar antes de continuar.")
    df["glicose_mg_dl"] = glicose
    return df, n_invalidos


def ordenar_observacoes(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena por doente e instante, a ordenação estável preserva a ordem
    original entre timestamps repetidos (análise determinística)"""
    return (
        df.sort_values(["doente_id", "timestamp"], kind="stable")
        .reset_index(drop=True)
    )


def formatar_duracao(td: pd.Timedelta) -> str:
    horas, resto = divmod(int(td.total_seconds()), 3600)
    return f"{horas}h{resto // 60:02d}min"


def auditar_dados(df: pd.DataFrame, n_invalidos: int,
                  estava_ordenado: bool) -> list[str]:
    por_doente = df.groupby("doente_id")
    cob = por_doente["timestamp"].agg(primeiro="min", ultimo="max")
    cob["duracao"] = cob["ultimo"] - cob["primeiro"]
    cob["n"] = por_doente.size()

    L = _titulo("1. AUDITORIA INICIAL (Tarefa 1)")
    L.append(f"Total de medições originais : {len(df)}")
    L.append(f"Número de indivíduos        : {df['doente_id'].nunique()}")
    L.append(f"Timestamps inválidos (NaT)  : {n_invalidos}")
    L.append(f"Primeiro timestamp global   : {df['timestamp'].min()}")
    L.append(f"Último timestamp global     : {df['timestamp'].max()}")
    L.append("Ficheiro ordenado por doente/tempo à entrada: "
             + ("sim" if estava_ordenado else "não (ordenado pelo programa)"))
    L.append("Tipos (após conversão): " + ", ".join(
        f"{c}={t}" for c, t in df[COLUNAS_OBRIGATORIAS].dtypes.astype(str).items()))
    L.append("Valores em falta nas 3 colunas originais: "
             f"{int(df[COLUNAS_OBRIGATORIAS].isna().sum().sum())}")
    L.append(f"Intervalo de glicose: {df['glicose_mg_dl'].min()} - "
             f"{df['glicose_mg_dl'].max()} mg/dL")
    L.append("")
    L.append("Cobertura temporal e medições por indivíduo:")
    L.append(f"  {'doente':<8}{'n_medicoes':>11}  {'primeiro':<21}"
             f"{'ultimo':<21}{'duracao':>9}")
    for doente, r in cob.iterrows():
        L.append(f"  {doente:<8}{r['n']:>11}  {str(r['primeiro']):<21}"
                 f"{str(r['ultimo']):<21}{formatar_duracao(r['duracao']):>9}")
    return L


# ---------------------------------------------------------------------------
# Timestamps duplicados
# ---------------------------------------------------------------------------

def resolver_timestamps_duplicados(df: pd.DataFrame
                                   ) -> tuple[pd.DataFrame, list[str]]:
    """Garante uma observação por (doente_id, timestamp).

    Regra documentada:
      * grupos com valores IGUAIS: repetição exata de exportação, não
        acrescenta informação -> mantém-se uma linha;
      * grupos com valores DIFERENTES: mantém-se o MENOR valor. É uma
        escolha conservadora para um estudo de hipoglicemia (nunca se
        'esconde' uma leitura baixa) e evita a média, que criaria um valor
        que o sensor nunca registou. O programa verifica se alguma escolha
        poderia mudar o lado do limiar de 70 mg/dL.
    """
    chave = ["doente_id", "timestamp"]
    g = df.groupby(chave)["glicose_mg_dl"].agg(
        n="size", n_distintos="nunique", minimo="min", maximo="max")
    rep = g[g["n"] > 1]
    iguais = rep[rep["n_distintos"] == 1]
    difer = rep[rep["n_distintos"] > 1]
    atravessam = difer[(difer["minimo"] < LIMIAR_HIPO)
                       & (difer["maximo"] >= LIMIAR_HIPO)]
    n_excedentes = int(len(df) - len(g))

    L = _titulo("2. TIMESTAMPS DUPLICADOS (Tarefa 2)")
    L.append(f"Pares doente_id + timestamp repetidos : {len(rep)}")
    L.append(f"  - duplicados completos (mesmo valor): {len(iguais)}")
    L.append(f"  - mesmo instante, valores diferentes: {len(difer)}")
    if len(difer):
        dif_max = int((difer["maximo"] - difer["minimo"]).max())
        L.append(f"    diferença máxima entre valores    : {dif_max} mg/dL")
    L.append(f"  - pares cuja escolha mudaria o lado do limiar de "
             f"{LIMIAR_HIPO} mg/dL: {len(atravessam)}")
    L.append(f"Linhas excedentes removidas           : {n_excedentes}")
    L.append("Regra: duplicado completo -> 1 linha; valores diferentes -> "
             "menor valor (critério conservador). Sem médias.")
    L.append("Justificação: diferenças de 2-3 mg/dL são compatíveis com "
             "ruído/reexportação; a regra torna a série única por "
             "(doente_id, timestamp).")
    if len(difer):
        L.append("Pares com valores diferentes (valores em ficheiro -> mantido):")
        for (doente, ts), r in difer.iterrows():
            vals = sorted(df[(df.doente_id == doente)
                             & (df.timestamp == ts)]["glicose_mg_dl"])
            L.append(f"  {doente} {ts}: {vals} -> {int(r['minimo'])}")

    unico = (df.groupby(chave, as_index=False)["glicose_mg_dl"].min()
             .sort_values(chave).reset_index(drop=True))
    if unico.duplicated(chave).any():
        raise ErroPipeline("Duplicados persistem após a regra.")
    return unico, L


# ---------------------------------------------------------------------------
# Regularidade da aquisição
# ---------------------------------------------------------------------------

def analisar_regularidade(df_ordenado: pd.DataFrame) -> list[str]:
    """Distribuição dos intervalos entre medições consecutivas (por doente,
    antes de resolver duplicados, para que os 0 min fiquem visíveis)"""
    dif = (df_ordenado.groupby("doente_id")["timestamp"].diff()
           .dropna().dt.total_seconds() / 60)
    contagem = dif.value_counts().sort_index()
    L = _titulo("3. REGULARIDADE DA AQUISIÇÃO (Tarefa 3)")
    L.append("Intervalos entre medições consecutivas (dentro de cada doente):")
    for minutos, n in contagem.items():
        L.append(f"  {minutos:>6.0f} min : {n}")
    L.append(f"Total de intervalos           : {len(dif)}")
    L.append(f"Mediana do intervalo          : {dif.median():.0f} min")
    L.append(f"Proporção de intervalos = 5min: {(dif == PASSO_MIN).mean():.2%}")
    L.append(f"Maior intervalo               : {dif.max():.0f} min")
    L.append("Conclusão: série aproximadamente regular (frequência nominal "
             "de 5 min) com timestamps repetidos, lacunas curtas (10-15 min) "
             "e uma lacuna longa. Por isso rolling por nº de linhas e por "
             "duração NÃO são equivalentes -> usa-se grelha regular + "
             "janelas por duração.")
    return L


# ---------------------------------------------------------------------------
# Grelha regular, gaps e série analítica
# ---------------------------------------------------------------------------

def regularizar_series(df_unico: pd.DataFrame) -> pd.DataFrame:
    """Grelha de 5 min por doente com asfreq (NaN onde não há medição).

    Regularizar != imputar: só se tornam explícitos os instantes sem
    observação; glicose_observada nunca é alterada.
    """
    partes = []
    for doente, d in df_unico.groupby("doente_id"):
        s = (d.set_index("timestamp")["glicose_mg_dl"]
             .astype(float).asfreq(FREQ))
        g = s.rename("glicose_observada").to_frame()
        g.insert(0, "doente_id", doente)
        partes.append(g.reset_index())
    return pd.concat(partes, ignore_index=True)


def tratar_gaps(grelha: pd.DataFrame
                ) -> tuple[pd.DataFrame, list[str]]:
    """Cria glicose_analitica a partir de glicose_observada

    Regra conservadora e verificável: interpola-se (linearmente no tempo)
    apenas lacunas INTERIORES com no máximo 3 posições consecutivas em falta
    (<= 15 min). Lacunas maiores ficam integralmente NaN: pode ter havido
    remoção do sensor ou falha técnica e não se inventa trajetória.
    """
    grelha = grelha.copy()
    analitica = []
    for _, d in grelha.groupby("doente_id", sort=False):
        obs = d.set_index("timestamp")["glicose_observada"]
        em_falta = obs.isna()
        id_corrida = (em_falta != em_falta.shift()).cumsum()
        tam_corrida = em_falta.groupby(id_corrida).transform("size")
        candidatos = em_falta & (tam_corrida <= MAX_POSICOES_INTERPOLAVEIS)
        interp = obs.interpolate(method="time", limit_area="inside")
        ana = obs.copy()
        ana[candidatos] = interp[candidatos]
        analitica.append(ana.to_numpy())
    grelha["glicose_analitica"] = np.concatenate(analitica)
    grelha["interpolada"] = (grelha["glicose_observada"].isna()
                             & grelha["glicose_analitica"].notna())

    n = len(grelha)
    n_obs = int(grelha["glicose_observada"].notna().sum())
    n_nan_antes = n - n_obs
    n_interp = int(grelha["interpolada"].sum())
    n_nan_depois = int(grelha["glicose_analitica"].isna().sum())

    # Dimensão das lacunas que ficaram por preencher
    L = _titulo("4. REGULARIZAÇÃO E TRATAMENTO DE GAPS (Tarefas 4-5)")
    L.append(f"Posições na grelha de 5 min              : {n}")
    L.append(f"Medições únicas (após duplicados)        : {n_obs}")
    L.append(f"Posições introduzidas pela regularização : {n_nan_antes}")
    L.append(f"Missingness ANTES da regra de interpolação: "
             f"{n_nan_antes} ({n_nan_antes / n:.2%})")
    L.append(f"Regra: interpolação linear no tempo, só lacunas interiores "
             f"de até {MAX_POSICOES_INTERPOLAVEIS} posições "
             f"(<= {MAX_POSICOES_INTERPOLAVEIS * PASSO_MIN} min).")
    L.append(f"Valores interpolados                     : {n_interp}")
    L.append(f"Valores que permanecem NaN               : {n_nan_depois}")
    L.append(f"Missingness DEPOIS da regra              : "
             f"{n_nan_depois} ({n_nan_depois / n:.2%})")
    por_doente = grelha.groupby("doente_id").agg(
        grelha=("glicose_observada", "size"),
        observadas=("glicose_observada", "count"),
        interpoladas=("interpolada", "sum"),
        nan_final=("glicose_analitica", lambda s: int(s.isna().sum())))
    L.append("Por doente (grelha / observadas / interpoladas / NaN final):")
    for doente, r in por_doente.iterrows():
        L.append(f"  {doente}: {r['grelha']} / {r['observadas']} / "
                 f"{int(r['interpoladas'])} / {r['nan_final']}")
    L.append("glicose_observada permanece inalterada; interpolação só em "
             "glicose_analitica. O target NUNCA usa valores interpolados.")
    return grelha, L


# ---------------------------------------------------------------------------
# Resumo horário
# ---------------------------------------------------------------------------

def resumir_por_hora(grelha: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Downsampling horário da glicose analítica, por doente.

    Convenção: intervalos [HH:00, HH+1:00), identificados pelo instante
    inicial (label='left', closed='left'). É um resumo paralelo: a série
    principal continua na grelha de 5 min.
    """
    linhas = []
    for doente, d in grelha.groupby("doente_id"):
        d = d.set_index("timestamp")
        r = d["glicose_analitica"].resample("1h", label="left", closed="left")
        res = r.agg(["mean", "min", "max", "count"])
        res["n_obs_reais"] = d["glicose_observada"].resample(
            "1h", label="left", closed="left").count()
        res["n_posicoes_grelha"] = d["glicose_analitica"].resample(
            "1h", label="left", closed="left").size()
        res.insert(0, "doente_id", doente)
        linhas.append(res.reset_index())
    out = pd.concat(linhas, ignore_index=True)
    out = out[["doente_id"] + [c for c in out.columns if c != "doente_id"]]
    out = out.rename(columns={
        "timestamp": "hora_inicio", "mean": "glicose_media",
        "min": "glicose_min", "max": "glicose_max",
        "count": "n_obs_validas"})
    out["glicose_media"] = out["glicose_media"].round(2)

    incompletas = out[out["n_obs_validas"] < out["n_posicoes_grelha"]]
    vazias = int((out["n_obs_validas"] == 0).sum())
    L = _titulo("5. RESUMO HORÁRIO (Tarefa 6)")
    L.append(f"Linhas exportadas (doente x hora)        : {len(out)}")
    L.append("Convenção: intervalos [HH:00, HH+1:00), rotulados pelo início "
             "(label='left', closed='left').")
    L.append("Estatísticas: média, mínimo, máximo e nº de valores válidos de "
             "glicose_analitica; n_obs_reais conta só medições observadas.")
    L.append(f"Horas com menos de 12 valores válidos    : {len(incompletas)}")
    L.append(f"Horas sem nenhum valor válido            : {vazias}")
    L.append("Perda de resolução: o resumo horário esconde a ordem e a "
             "velocidade das descidas dentro da hora; por isso a média vem "
             "sempre acompanhada do nº de valores válidos.")
    return out, L


# ---------------------------------------------------------------------------
# Features temporais (passado e presente)
# ---------------------------------------------------------------------------

def criar_features_temporais(grelha: pd.DataFrame) -> pd.DataFrame:
    """Features a partir de glicose_analitica, sempre dentro de cada doente.

    * lags: shift(k) sobre a grelha REGULAR -> k posições = 5k minutos.
      Aplicado por doente, para não atravessar a fronteira entre indivíduos.
    * janelas: rolling('15min') terminada em t (closed='right'), nunca
      centrada. min_periods=3 exige as 3 leituras da janela: o início de cada
      série e as zonas após lacunas longas ficam NaN, não são preenchidas.
    * ewm: adjust=False só usa passado e presente; fica NaN onde a janela
      de 15 min está incompleta (evita arrastar estado antigo após um gap).
    """
    partes = []
    for _, d in grelha.groupby("doente_id", sort=False):
        d = d.copy()
        s = d.set_index("timestamp")["glicose_analitica"]
        d["glicose_atual"] = s.to_numpy()
        d["glicose_lag_5min"] = s.shift(1).to_numpy()
        d["glicose_lag_10min"] = s.shift(2).to_numpy()
        d["glicose_lag_15min"] = s.shift(3).to_numpy()
        d["delta_5min"] = d["glicose_atual"] - d["glicose_lag_5min"]
        roll = s.rolling("15min", min_periods=JANELA_MIN_PERIODOS)
        d["media_movel_15min"] = roll.mean().to_numpy()
        # apply com np.std (ddof=1): o rolling().std() incremental do pandas
        # deixa ruído ~1e-7 onde o desvio exato é 0 ou seja leituras iguais
        d["desvio_padrao_movel_15min"] = roll.apply(
            lambda a: np.std(a, ddof=1), raw=True).to_numpy()
        ewm = s.ewm(span=EWM_SPAN, adjust=False,
                    min_periods=JANELA_MIN_PERIODOS).mean().to_numpy()
        d["ewm_span6"] = np.where(d["media_movel_15min"].notna(), ewm, np.nan)
        partes.append(d)
    return pd.concat(partes, ignore_index=True)


# ---------------------------------------------------------------------------
# Variável-alvo
# ---------------------------------------------------------------------------

def criar_target(df: pd.DataFrame) -> pd.DataFrame:
    """hipoglicemia_30min a partir de glicose_OBSERVADA em t+30 min.

    Não se usa glicose interpolada para fabricar um rótulo futuro: sem
    medição real exatamente 6 posições à frente, o alvo fica NaN.
    shift(-6) por doente desloca valores (não o índice) e respeita a grelha.
    """
    df = df.copy()
    futuro = df.groupby("doente_id")["glicose_observada"].shift(-HORIZONTE_POS)
    df["glicose_observada_t30"] = futuro
    df[TARGET] = np.where(futuro.isna(), np.nan,
                          (futuro < LIMIAR_HIPO).astype(float))
    return df


# ---------------------------------------------------------------------------
# Dataset de modelação, X e y
# ---------------------------------------------------------------------------

def construir_dataset_modelacao(df: pd.DataFrame
                                ) -> tuple[pd.DataFrame, list[str]]:
    """Seleciona linhas elegíveis, quantificando cada exclusão por motivo.

    Auditoria de leakage (Tarefa 10): glicose_atual exige leitura REAL em t.
    Assim, qualquer valor interpolado numa janela terminada em t foi
    calculado entre leituras reais <= t; nunca entra uma leitura posterior.
    """
    n0 = len(df)
    restante = df
    L = _titulo("6. ELEGIBILIDADE PARA MODELAÇÃO (Tarefas 10-11)")
    L.append(f"Posições na grelha                              : {n0}")

    def excluir(mask: pd.Series, motivo: str) -> None:
        nonlocal restante
        n = int(mask.sum())
        L.append(f"  - excluídas: {motivo:<45}: {n}")
        restante = restante[~mask]

    excluir(restante["glicose_observada"].isna(),
            "sem glicose observada em t")
    excluir(restante["glicose_observada"] < LIMIAR_HIPO,
            f"glicose atual < {LIMIAR_HIPO} (já hipoglicémica)")
    excluir(restante[TARGET].isna(), "sem observação real em t+30min")

    cols_feat = FEATURES_TEMPORAIS
    sem_feat = restante[cols_feat].isna().any(axis=1)
    L.append(f"  - excluídas: {'features mínimas em falta':<45}: "
             f"{int(sem_feat.sum())}")
    for c in cols_feat:
        n = int(restante[c].isna().sum())
        if n:
            L.append(f"        (NaN em {c}: {n})")
    restante = restante[~sem_feat]

    L.append(f"Observações elegíveis                           : "
             f"{len(restante)}")
    L.append(f"Total excluído                                  : "
             f"{n0 - len(restante)}")
    prev = restante[TARGET].mean()
    L.append(f"Prevalência de {TARGET}: {prev:.2%} "
             f"({int(restante[TARGET].sum())} positivos)")

    cols = (["doente_id", "timestamp"] + cols_feat
            + ["media_movel_15min", "ewm_span6", TARGET])
    cols = list(dict.fromkeys(cols))
    modelacao = restante[cols].copy()
    modelacao[TARGET] = modelacao[TARGET].astype(int)
    modelacao = modelacao.sort_values(["doente_id", "timestamp"]).reset_index(
        drop=True)
    L.append(f"ewm_span6 (extra, não usada nos modelos): span={EWM_SPAN}, "
             "adjust=False, só passado/presente.")
    return modelacao, L


def construir_X_y(modelacao: pd.DataFrame
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """X (basal e temporal) e y explícitos, sem doente_id, timestamp ou alvo."""
    X_basal = modelacao[FEATURES_BASAL].copy()
    X_temporal = modelacao[FEATURES_TEMPORAIS].copy()
    y = modelacao[TARGET].copy()
    for X in (X_basal, X_temporal):
        proibidas = {TARGET, "doente_id", "timestamp"} & set(X.columns)
        if proibidas:
            raise ErroPipeline(f"Colunas proibidas em X: {proibidas}")
    return X_basal, X_temporal, y


# ---------------------------------------------------------------------------
# Divisão temporal treino/teste (SPLIT)
# ---------------------------------------------------------------------------

def separar_treino_teste_temporal(modelacao: pd.DataFrame
                                  ) -> tuple[pd.Index, pd.Index, pd.DataFrame,
                                             list[str]]:
    """70% iniciais de cada doente para treino e 30% finais para teste.

    A partição é determinada pela ordem temporal, não por sorteio. Um doente
    sem linhas suficientes para as duas partições é excluído da modelação e
    registado no relatório (não se aborta o estudo inteiro por um doente);
    se não sobrar nenhum, o programa pára. Devolve os índices (partilhados
    pelos dois modelos), os timestamps de fronteira e os avisos.
    """
    idx_treino, idx_teste, fronteiras, avisos = [], [], [], []
    for doente, d in modelacao.groupby("doente_id"):
        d = d.sort_values("timestamp")
        n_tr = int(np.floor(FRACAO_TREINO * len(d)))
        if n_tr < 1 or len(d) - n_tr < 1:
            avisos.append(
                f"AVISO: doente {doente} excluído da divisão treino/teste "
                f"({len(d)} observações elegíveis, insuficientes).")
            continue
        idx_treino.extend(d.index[:n_tr])
        idx_teste.extend(d.index[n_tr:])
        fronteiras.append({
            "doente_id": doente, "n_treino": n_tr,
            "n_teste": len(d) - n_tr,
            "ultimo_treino": d["timestamp"].iloc[n_tr - 1],
            "primeiro_teste": d["timestamp"].iloc[n_tr]})
    if not idx_treino or not idx_teste:
        raise ErroPipeline("Treino ou teste vazio após a divisão temporal.")
    return (pd.Index(idx_treino), pd.Index(idx_teste),
            pd.DataFrame(fronteiras), avisos)


# ---------------------------------------------------------------------------
# Modelação
# ---------------------------------------------------------------------------

def criar_pipeline() -> Pipeline:
    """StandardScaler + regressão logística, parâmetros simples.

    O scaler é ajustado só no treino (da fit do Pipeline) e apenas aplicado ao
    teste (predict), evitando fuga de desvio-padrão do teste.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=1000,
                                      random_state=RANDOM_STATE)),
    ])


def ajustar_modelos(X_basal, X_temporal, y, idx_treino) -> dict:
    y_tr = y.loc[idx_treino]
    if y_tr.nunique() < 2:
        raise ErroPipeline("O treino só contém uma classe.")
    modelos = {}
    for nome, X in (("basal", X_basal), ("temporal", X_temporal)):
        pipe = criar_pipeline()
        pipe.fit(X.loc[idx_treino], y_tr)
        modelos[nome] = pipe
    return modelos


# ---------------------------------------------------------------------------
# Avaliação
# ---------------------------------------------------------------------------

def _metricas(y_true, y_pred, proba) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensibilidade": tp / (tp + fn) if (tp + fn) else float("nan"),
        "especificidade": tn / (tn + fp) if (tn + fp) else float("nan"),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "auc": roc_auc_score(y_true, proba),
    }


def avaliar_modelos(modelos, X_basal, X_temporal, y, modelacao,
                    idx_teste) -> tuple[dict, pd.DataFrame]:
    y_te = y.loc[idx_teste]
    if y_te.nunique() < 2:
        raise ErroPipeline("O teste só contém uma classe: sensibilidade ou "
                           "especificidade indefinidas.")
    previsoes = modelacao.loc[idx_teste, ["doente_id", "timestamp"]].copy()
    previsoes["y_verdadeiro"] = y_te
    resultados = {}
    for nome, X in (("basal", X_basal), ("temporal", X_temporal)):
        pipe = modelos[nome]
        pred = pipe.predict(X.loc[idx_teste])  # classe (limiar 0.5)
        proba = pipe.predict_proba(X.loc[idx_teste])[:, 1]  # P(classe 1)
        previsoes[f"previsao_{nome}"] = pred
        previsoes[f"proba_{nome}"] = proba.round(6)
        resultados[nome] = _metricas(y_te, pred, proba)
    return resultados, previsoes.reset_index(drop=True)


def matriz_para_df(m: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [[m["TN"], m["FP"]], [m["FN"], m["TP"]]],
        index=["real_0", "real_1"], columns=["previsto_0", "previsto_1"])


def escrever_resumo_modelos(resultados, y, idx_treino, idx_teste,
                            fronteiras, modelos, previsoes,
                            caminho: Path) -> None:
    y_tr, y_te = y.loc[idx_treino], y.loc[idx_teste]
    b, t = resultados["basal"], resultados["temporal"]
    L = ["RESUMO DOS MODELOS - Caso #3 (CGM)", "=" * 60, ""]
    L.append(f"Alvo: {TARGET} (1 = glicose < {LIMIAR_HIPO} mg/dL em t+30 min; "
             f"só linhas com glicose atual >= {LIMIAR_HIPO}).")
    L.append("Modelo basal   : " + ", ".join(FEATURES_BASAL))
    L.append("Modelo temporal: " + ", ".join(FEATURES_TEMPORAIS))
    L.append("Pipeline: StandardScaler + LogisticRegression "
             f"(max_iter=1000, limiar 0.5, random_state={RANDOM_STATE}).")
    L += _titulo("Desenho treino/teste (temporal, por doente)")
    L.append(f"Treino: {len(y_tr)} observações | prevalência "
             f"{y_tr.mean():.2%} ({int(y_tr.sum())} positivos)")
    L.append(f"Teste : {len(y_te)} observações | prevalência "
             f"{y_te.mean():.2%} ({int(y_te.sum())} positivos)")
    L.append("Fronteiras por doente (último treino | primeiro teste):")
    for _, r in fronteiras.iterrows():
        L.append(f"  {r['doente_id']}: treino={r['n_treino']} "
                 f"(até {r['ultimo_treino']}) | teste={r['n_teste']} "
                 f"(desde {r['primeiro_teste']})")
    L += _titulo("Métricas no conjunto de teste")
    L.append(f"{'':<16}{'Basal':>12}{'Temporal':>12}")
    for chave, nome in [("accuracy", "Accuracy"),
                        ("sensibilidade", "Sensibilidade"),
                        ("especificidade", "Especificidade")]:
        L.append(f"{nome:<16}{b[chave]:>12.4f}{t[chave]:>12.4f}")
    for chave in ["TP", "FP", "FN", "TN"]:
        L.append(f"{chave:<16}{b[chave]:>12d}{t[chave]:>12d}")
    L.append(f"{'AUC (compl.)':<16}{b['auc']:>12.4f}{t['auc']:>12.4f}")
    L += _titulo("Comparação automática")

    def comparar(chave: str, nome: str) -> str:
        if np.isclose(b[chave], t[chave]):
            return f"{nome}: idêntica nos dois modelos ({b[chave]:.4f})."
        melhor = "temporal" if t[chave] > b[chave] else "basal"
        return (f"{nome}: maior no modelo {melhor} "
                f"(basal {b[chave]:.4f} vs temporal {t[chave]:.4f}).")

    L.append(comparar("sensibilidade", "Sensibilidade"))
    L.append(comparar("especificidade", "Especificidade"))
    L.append(f"Falsos negativos: basal {b['FN']} vs temporal {t['FN']} "
             f"(de {int(y_te.sum())} eventos positivos no teste).")
    L.append("")
    L.append("Cautelas: o teste são observações POSTERIORES dos mesmos "
             "doentes, não doentes novos; a amostra é pequena (8 doentes, "
             "~24 h cada); as diferenças devem ser lidas com prudência e "
             "não demonstram validação clínica. Projeto pedagógico.")
    coefs = modelos["temporal"].named_steps["logreg"].coef_[0]
    L += _titulo("Coeficientes padronizados do modelo temporal")
    for nome, c in zip(FEATURES_TEMPORAIS, coefs):
        L.append(f"  {nome:<28}{c:>9.4f}")

    # Exploração ADICIONAL, separada do resultado principal (limiar 0.5).
    # O limiar é fixado a priori como a prevalência do TREINO (não é
    # afinado no teste), só para mostrar o efeito do limiar numa classe rara.
    limiar = float(y_tr.mean())
    L += _titulo(f"Exploração adicional (não é o resultado principal): "
                 f"limiar = prevalência do treino = {limiar:.3f}")
    for nome in ("basal", "temporal"):
        pred = (previsoes[f"proba_{nome}"] >= limiar).astype(int)
        m = _metricas(y_te.to_numpy(), pred.to_numpy(),
                      previsoes[f"proba_{nome}"].to_numpy())
        L.append(f"  {nome:<9} sens={m['sensibilidade']:.4f} "
                 f"esp={m['especificidade']:.4f} acc={m['accuracy']:.4f} "
                 f"TP={m['TP']} FP={m['FP']} FN={m['FN']} TN={m['TN']}")
    L.append("  (Com a classe positiva rara, o limiar 0.5 raramente prevê "
             "positivos; a AUC acima não depende do limiar.)")
    caminho.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Análise temporal adicional (rolling por linhas vs por duração)
# ---------------------------------------------------------------------------

def analise_temporal_adicional(df_unico: pd.DataFrame, caminho: Path) -> None:
    """Compara rolling(3) com rolling('15min') numa série IRREGULAR.

    Escolhe-se o doente com mais intervalos diferentes de 5 min, não cria
    nenhum classificador: demonstra que janelas por nº de observações e por
    duração só coincidem quando a frequência é fixa.
    """
    dif = df_unico.groupby("doente_id")["timestamp"].diff().dt.total_seconds() / 60
    irregulares = (dif.notna() & (dif != PASSO_MIN)).groupby(
        df_unico["doente_id"]).sum()
    doente = irregulares.idxmax()
    s = (df_unico[df_unico.doente_id == doente]
         .set_index("timestamp")["glicose_mg_dl"].astype(float))
    por_obs = s.rolling(3, min_periods=1).mean()
    por_tempo = s.rolling("15min", min_periods=1).mean()
    d = (por_obs - por_tempo).abs()
    difere = d > 1e-9
    L = ["ANÁLISE TEMPORAL ADICIONAL (Tarefa 20)", "=" * 60, "",
         f"Doente analisado: {doente} (série original, sem grelha; "
         f"{int(irregulares[doente])} intervalos diferentes de 5 min).",
         "Comparação: rolling(3) [3 linhas] vs rolling('15min') [duração].",
         f"Posições da série               : {len(s)}",
         f"Posições com resultados distintos: {int(difere.sum())}",
         f"Diferença máxima absoluta        : {d.max():.2f} mg/dL", ""]
    if difere.any():
        L.append("Exemplos (instante, rolling(3), rolling('15min')):")
        for ts in list(d[difere].sort_values(ascending=False).index[:5]):
            L.append(f"  {ts}: {por_obs[ts]:.2f} | {por_tempo[ts]:.2f}")
    L += ["",
          "Interpretação: após uma lacuna, rolling(3) continua a misturar "
          "leituras de há mais de 15 min (janela por nº de linhas), enquanto "
          "rolling('15min') só inclui o que cabe na duração. Na grelha "
          "regular de 5 min as duas coincidem, por isso as features usam "
          "rolling('15min') com min_periods=3.",
          "Informação perdida/suavizada: a média móvel suaviza picos e "
          "descidas rápidas; por isso não substitui a série original."]

    # shift(1) desloca VALORES (linha anterior, seja qual for o intervalo);
    # shift(1, freq='5min') desloca o ÍNDICE (cada valor passa para t+5).
    por_valor = s.shift(1)
    por_indice = s.shift(1, freq=FREQ).reindex(s.index)
    distintos = int((por_valor.notna() & (por_valor != por_indice)).sum())
    L += ["", "shift(1) vs shift(1, freq='5min') (série original, sem grelha):",
          f"  posições em que o 'valor anterior' difere: {distintos}",
          "  shift(1) traz a linha anterior mesmo após uma lacuna; "
          "shift(1, freq='5min') só traz o valor de há exatamente 5 min "
          "(NaN se não existir). Na grelha regular coincidem."]
    caminho.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Validação do pipeline
# ---------------------------------------------------------------------------

def validar_pipeline(grelha, df_features, modelacao, X_basal, X_temporal,
                     y, idx_treino, idx_teste) -> list[str]:
    """Verificações estruturais: falha de forma compreensível se alguma
    condição essencial não se verificar."""
    def exigir(cond: bool, msg: str) -> None:
        if not cond:
            raise ErroPipeline(f"Validação falhou: {msg}")

    #  timestamps ordenados e únicos por doente, grelha de 5 min
    for doente, d in grelha.groupby("doente_id"):
        exigir(d["timestamp"].is_monotonic_increasing and
               d["timestamp"].is_unique,
               f"timestamps não ordenados/únicos em {doente}")
        passos = d["timestamp"].diff().dropna()
        exigir((passos == pd.Timedelta(FREQ)).all(),
               f"grelha de 5 min quebrada em {doente}")

    #  lags iniciais NaN ( as 3 primeiras posições de cada doente)
    for _, d in df_features.groupby("doente_id"):
        exigir(d["glicose_lag_5min"].iloc[:1].isna().all() and
               d["glicose_lag_10min"].iloc[:2].isna().all() and
               d["glicose_lag_15min"].iloc[:3].isna().all(),
               "lags iniciais deveriam ser NaN")

    # Alvo ausente sem observação real em t+30 (verificação independente,
    # por consulta do timestamp t+30 e não por shift).
    obs = grelha.set_index(["doente_id", "timestamp"])["glicose_observada"]
    alvo = df_features.set_index(["doente_id", "timestamp"])[TARGET]
    chaves = pd.MultiIndex.from_arrays([
        df_features["doente_id"],
        df_features["timestamp"] + pd.Timedelta(minutes=HORIZONTE_MIN)])
    futuro = obs.reindex(chaves).to_numpy()
    esperado_nan = np.isnan(futuro)
    exigir((alvo.isna().to_numpy() == esperado_nan).all(),
           "target presente/ausente inconsistente com t+30 observado")
    ok = ~esperado_nan
    exigir(((futuro[ok] < LIMIAR_HIPO).astype(float)
            == alvo.to_numpy()[ok]).all(), "valor do target incorreto")

    #  nenhuma feature usa o futuro: recomputar só com dados <= t
    amostra = modelacao.merge(
        grelha[["doente_id", "timestamp", "glicose_analitica"]],
        on=["doente_id", "timestamp"], how="left")
    serie = grelha.set_index(["doente_id", "timestamp"])["glicose_analitica"]
    for _, r in amostra.iterrows():
        t0 = r["timestamp"]
        janela = [serie.get((r["doente_id"], t0 - pd.Timedelta(minutes=m)),
                            np.nan) for m in (0, 5, 10)]
        exigir(np.isclose(np.mean(janela), r["media_movel_15min"]) and
               np.isclose(np.std(janela, ddof=1),
                          r["desvio_padrao_movel_15min"]) and
               np.isclose(janela[1], r["glicose_lag_5min"]) and
               np.isclose(janela[0] - janela[1], r["delta_5min"]),
               f"feature inconsistente com 'só passado' em "
               f"{r['doente_id']} {t0}")

    #  X e y alinhados mesma população nos dois modelos
    exigir(len(X_basal) == len(X_temporal) == len(y),
           "X e y com nº de observações diferente")
    exigir(X_basal.index.equals(X_temporal.index), "populações diferentes")
    exigir(TARGET not in X_temporal.columns, "alvo dentro de X")

    #  teste posterior ao treino, por cada doente
    for doente, d in modelacao.groupby("doente_id"):
        tr = d.index.intersection(idx_treino)
        te = d.index.intersection(idx_teste)
        exigir(modelacao.loc[tr, "timestamp"].max()
               < modelacao.loc[te, "timestamp"].min(),
               f"teste não é posterior ao treino em {doente}")
    exigir(len(idx_treino.intersection(idx_teste)) == 0,
           "treino e teste sobrepõem-se")

    return ["", "VALIDAÇÃO FINAL (secção 26): todas as verificações "
            "passaram (ordem, grelha 5 min, lags iniciais, alvo vs t+30, "
            "features só com passado, X/y, treino < teste)."]


# ---------------------------------------------------------------------------
# Exportação
# ---------------------------------------------------------------------------

def exportar_resultados(resumo_temporal: list[str], horario, modelacao,
                        previsoes, resultados) -> None:
    PASTA_OUTPUTS.mkdir(parents=True, exist_ok=True)
    cab = ["RESUMO TEMPORAL - Caso #3 (CGM)", "=" * 60]
    (PASTA_OUTPUTS / "resumo_temporal.txt").write_text(
        "\n".join(cab + resumo_temporal) + "\n", encoding="utf-8")
    horario.to_csv(PASTA_OUTPUTS / "resumo_horario.csv", index=False)
    modelacao.to_csv(PASTA_OUTPUTS / "dataset_modelacao.csv", index=False)
    previsoes.to_csv(PASTA_OUTPUTS / "previsoes_teste.csv", index=False)
    for nome in ("basal", "temporal"):
        matriz_para_df(resultados[nome]).to_csv(
            PASTA_OUTPUTS / f"matriz_confusao_{nome}.csv")


OUTPUTS_OBRIGATORIOS = [
    "resumo_temporal.txt", "resumo_horario.csv", "dataset_modelacao.csv",
    "previsoes_teste.csv", "matriz_confusao_basal.csv",
    "matriz_confusao_temporal.csv", "resumo_modelos.txt",
]


def verificar_outputs() -> None:
    em_falta = [f for f in OUTPUTS_OBRIGATORIOS
                if not (PASTA_OUTPUTS / f).exists()
                or (PASTA_OUTPUTS / f).stat().st_size == 0]
    if em_falta:
        raise ErroPipeline(f"Outputs obrigatórios em falta: {em_falta}")


def main() -> int:
    try:
        bruto = carregar_dados()
        estava_ordenado = bool(
            pd.to_datetime(bruto["timestamp"], errors="coerce")
            .groupby(bruto["doente_id"])
            .apply(lambda s: s.is_monotonic_increasing).all())
        df, n_invalidos = validar_timestamps(bruto)
        df = ordenar_observacoes(df)
        rel = auditar_dados(df, n_invalidos, estava_ordenado)

        df_unico, l = resolver_timestamps_duplicados(df)
        rel += l
        rel += analisar_regularidade(df)

        grelha, l = tratar_gaps(regularizar_series(df_unico))
        rel += l
        horario, l = resumir_por_hora(grelha)
        rel += l

        feats = criar_target(criar_features_temporais(grelha))
        modelacao, l = construir_dataset_modelacao(feats)
        rel += l
        X_basal, X_temporal, y = construir_X_y(modelacao)

        idx_tr, idx_te, fronteiras, avisos = separar_treino_teste_temporal(
            modelacao)
        rel += avisos
        # Linhas de doentes excluídos saem de X e y, para os dois modelos
        # continuarem a usar exatamente a mesma população.
        manter = idx_tr.append(idx_te)
        modelacao = modelacao.loc[manter.sort_values()]
        X_basal, X_temporal, y = (X_basal.loc[modelacao.index],
                                  X_temporal.loc[modelacao.index],
                                  y.loc[modelacao.index])
        rel += validar_pipeline(grelha, feats, modelacao, X_basal,
                                X_temporal, y, idx_tr, idx_te)

        modelos = ajustar_modelos(X_basal, X_temporal, y, idx_tr)
        resultados, previsoes = avaliar_modelos(
            modelos, X_basal, X_temporal, y, modelacao, idx_te)

        exportar_resultados(rel, horario, modelacao, previsoes, resultados)
        escrever_resumo_modelos(resultados, y, idx_tr, idx_te, fronteiras,
                                modelos, previsoes,
                                PASTA_OUTPUTS / "resumo_modelos.txt")
        analise_temporal_adicional(
            df_unico, PASTA_OUTPUTS / "analise_adicional.txt")
        verificar_outputs()
    except ErroPipeline as erro:
        # Interrupção controlada, sem esconder o problema (secção 31).
        print(f"ERRO: {erro}", file=sys.stderr)
        return 1

    print("Pipeline concluído. Outputs em:", PASTA_OUTPUTS.name + "/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Caso #3 - Antecipação de Hipoglicemia com Monitorização Contínua da Glicose

Pergunta: a trajetória recente da glicose antecipa melhor uma hipoglicemia
(< 70 mg/dL) daqui a 30 minutos do que apenas a glicose atual?

Execução : python main.py
Entrada  : data/dados_cgm.csv
Saídas   : outputs/

"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent
CAMINHO_DADOS = RAIZ / "data" / "dados_cgm.csv"
PASTA_OUTPUTS = RAIZ / "outputs"

COLUNAS_OBRIGATORIAS = ["doente_id", "timestamp", "glicose_mg_dl"]
FREQ = "5min"
PASSO_MIN = 5
HORIZONTE_MIN = 30
HORIZONTE_POS = HORIZONTE_MIN // PASSO_MIN  # 6 posições na grelha de 5 min
LIMIAR_HIPO = 70  # mg/dL
MAX_POSICOES_INTERPOLAVEIS = 3  # lacunas de até 15 min (3 posições em falta)
JANELA_MIN_PERIODOS = 3  # janela de 15 min = 3 pontos de 5 min, todos válidos
EWM_SPAN = 6  # ~30 min de memória; só usa passado e presente
FRACAO_TREINO = 0.70 #SPLIT
RANDOM_STATE = 42

FEATURES_BASAL = ["glicose_atual"]
FEATURES_TEMPORAIS = [
    "glicose_atual",
    "glicose_lag_5min",
    "glicose_lag_10min",
    "glicose_lag_15min",
    "delta_5min",
    "media_movel_15min",
    "desvio_padrao_movel_15min",
]
TARGET = "hipoglicemia_30min"


class ErroPipeline(Exception):
    """Erro estrutural do pipeline, com mensagem compreensível"""


def _titulo(texto: str) -> list[str]:
    return ["", texto, "-" * 60]


# ---------------------------------------------------------------------------
# Conversão temporal e auditoria inicial
# ---------------------------------------------------------------------------

def carregar_dados(caminho: Path = CAMINHO_DADOS) -> pd.DataFrame:
    """Lê o CSV original sem alterar valores."""
    if not caminho.exists():
        raise ErroPipeline(f"Ficheiro de dados não encontrado: {caminho}")
    # utf-8-sig: o ficheiro tem BOM, que contaminaria o nome da 1.ª coluna.
    df = pd.read_csv(caminho, encoding="utf-8-sig")
    em_falta = [c for c in COLUNAS_OBRIGATORIAS if c not in df.columns]
    if em_falta:
        raise ErroPipeline(f"Colunas obrigatórias ausentes: {em_falta}")
    if df.empty:
        raise ErroPipeline("O ficheiro de dados está vazio.")
    return df


def validar_timestamps(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Converte 'timestamp' para datetime e quantifica inválidos

    Tem de preceder qualquer ordenação: ordenar texto ordena caracteres,
    não instantes. errors="coerce" permite contar os NaT em vez de rebentar.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    n_invalidos = int(df["timestamp"].isna().sum())
    if n_invalidos > 0:
        # Sem instante não há posição temporal: não se descartam linhas
        # em silêncio.
        raise ErroPipeline(
            f"{n_invalidos} timestamps não convertíveis (NaT). "
            "Investigar antes de continuar."
        )
    if df["glicose_mg_dl"].isna().any():
        raise ErroPipeline("Existem valores de glicose em falta no ficheiro.")
    return df, n_invalidos


def ordenar_observacoes(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena por doente e instante, a ordenação estável preserva a ordem
    original entre timestamps repetidos (análise determinística)"""
    return (
        df.sort_values(["doente_id", "timestamp"], kind="stable")
        .reset_index(drop=True)
    )


def formatar_duracao(td: pd.Timedelta) -> str:
    horas, resto = divmod(int(td.total_seconds()), 3600)
    return f"{horas}h{resto // 60:02d}min"


def auditar_dados(df: pd.DataFrame, n_invalidos: int,
                  estava_ordenado: bool) -> list[str]:
    por_doente = df.groupby("doente_id")
    cob = por_doente["timestamp"].agg(primeiro="min", ultimo="max")
    cob["duracao"] = cob["ultimo"] - cob["primeiro"]
    cob["n"] = por_doente.size()

    L = _titulo("1. AUDITORIA INICIAL (Tarefa 1)")
    L.append(f"Total de medições originais : {len(df)}")
    L.append(f"Número de indivíduos        : {df['doente_id'].nunique()}")
    L.append(f"Timestamps inválidos (NaT)  : {n_invalidos}")
    L.append(f"Primeiro timestamp global   : {df['timestamp'].min()}")
    L.append(f"Último timestamp global     : {df['timestamp'].max()}")
    L.append("Ficheiro ordenado por doente/tempo à entrada: "
             + ("sim" if estava_ordenado else "não (ordenado pelo programa)"))
    L.append("Tipos (após conversão): " + ", ".join(
        f"{c}={t}" for c, t in df[COLUNAS_OBRIGATORIAS].dtypes.astype(str).items()))
    L.append("Valores em falta nas 3 colunas originais: "
             f"{int(df[COLUNAS_OBRIGATORIAS].isna().sum().sum())}")
    L.append(f"Intervalo de glicose: {df['glicose_mg_dl'].min()} - "
             f"{df['glicose_mg_dl'].max()} mg/dL")
    L.append("")
    L.append("Cobertura temporal e medições por indivíduo:")
    L.append(f"  {'doente':<8}{'n_medicoes':>11}  {'primeiro':<21}"
             f"{'ultimo':<21}{'duracao':>9}")
    for doente, r in cob.iterrows():
        L.append(f"  {doente:<8}{r['n']:>11}  {str(r['primeiro']):<21}"
                 f"{str(r['ultimo']):<21}{formatar_duracao(r['duracao']):>9}")
    return L


# ---------------------------------------------------------------------------
# Timestamps duplicados
# ---------------------------------------------------------------------------

def resolver_timestamps_duplicados(df: pd.DataFrame
                                   ) -> tuple[pd.DataFrame, list[str]]:
    """Garante uma observação por (doente_id, timestamp).

    Regra documentada:
      * grupos com valores IGUAIS: repetição exata de exportação, não
        acrescenta informação -> mantém-se uma linha;
      * grupos com valores DIFERENTES: mantém-se o MENOR valor. É uma
        escolha conservadora para um estudo de hipoglicemia (nunca se
        'esconde' uma leitura baixa) e evita a média, que criaria um valor
        que o sensor nunca registou. O programa verifica se alguma escolha
        poderia mudar o lado do limiar de 70 mg/dL.
    """
    chave = ["doente_id", "timestamp"]
    g = df.groupby(chave)["glicose_mg_dl"].agg(
        n="size", n_distintos="nunique", minimo="min", maximo="max")
    rep = g[g["n"] > 1]
    iguais = rep[rep["n_distintos"] == 1]
    difer = rep[rep["n_distintos"] > 1]
    atravessam = difer[(difer["minimo"] < LIMIAR_HIPO)
                       & (difer["maximo"] >= LIMIAR_HIPO)]
    n_excedentes = int(len(df) - len(g))

    L = _titulo("2. TIMESTAMPS DUPLICADOS (Tarefa 2)")
    L.append(f"Pares doente_id + timestamp repetidos : {len(rep)}")
    L.append(f"  - duplicados completos (mesmo valor): {len(iguais)}")
    L.append(f"  - mesmo instante, valores diferentes: {len(difer)}")
    if len(difer):
        dif_max = int((difer["maximo"] - difer["minimo"]).max())
        L.append(f"    diferença máxima entre valores    : {dif_max} mg/dL")
    L.append(f"  - pares cuja escolha mudaria o lado do limiar de "
             f"{LIMIAR_HIPO} mg/dL: {len(atravessam)}")
    L.append(f"Linhas excedentes removidas           : {n_excedentes}")
    L.append("Regra: duplicado completo -> 1 linha; valores diferentes -> "
             "menor valor (critério conservador). Sem médias.")
    L.append("Justificação: diferenças de 2-3 mg/dL são compatíveis com "
             "ruído/reexportação; a regra torna a série única por "
             "(doente_id, timestamp).")
    if len(difer):
        L.append("Pares com valores diferentes (valores em ficheiro -> mantido):")
        for (doente, ts), r in difer.iterrows():
            vals = sorted(df[(df.doente_id == doente)
                             & (df.timestamp == ts)]["glicose_mg_dl"])
            L.append(f"  {doente} {ts}: {vals} -> {int(r['minimo'])}")

    unico = (df.groupby(chave, as_index=False)["glicose_mg_dl"].min()
             .sort_values(chave).reset_index(drop=True))
    if unico.duplicated(chave).any():
        raise ErroPipeline("Duplicados persistem após a regra.")
    return unico, L


# ---------------------------------------------------------------------------
# Regularidade da aquisição
# ---------------------------------------------------------------------------

def analisar_regularidade(df_ordenado: pd.DataFrame) -> list[str]:
    """Distribuição dos intervalos entre medições consecutivas (por doente,
    antes de resolver duplicados, para que os 0 min fiquem visíveis)"""
    dif = (df_ordenado.groupby("doente_id")["timestamp"].diff()
           .dropna().dt.total_seconds() / 60)
    contagem = dif.value_counts().sort_index()
    L = _titulo("3. REGULARIDADE DA AQUISIÇÃO (Tarefa 3)")
    L.append("Intervalos entre medições consecutivas (dentro de cada doente):")
    for minutos, n in contagem.items():
        L.append(f"  {minutos:>6.0f} min : {n}")
    L.append(f"Total de intervalos           : {len(dif)}")
    L.append(f"Mediana do intervalo          : {dif.median():.0f} min")
    L.append(f"Proporção de intervalos = 5min: {(dif == PASSO_MIN).mean():.2%}")
    L.append(f"Maior intervalo               : {dif.max():.0f} min")
    L.append("Conclusão: série aproximadamente regular (frequência nominal "
             "de 5 min) com timestamps repetidos, lacunas curtas (10-15 min) "
             "e uma lacuna longa. Por isso rolling por nº de linhas e por "
             "duração NÃO são equivalentes -> usa-se grelha regular + "
             "janelas por duração.")
    return L


# ---------------------------------------------------------------------------
# Grelha regular,gaps e série analítica
# ---------------------------------------------------------------------------

def regularizar_series(df_unico: pd.DataFrame) -> pd.DataFrame:
    """Grelha de 5 min por doente com as freq (NaN onde não há medição).

    Regularizar != imputar: aqui só se tornam explícitos os instantes sem observação, a glicose_observada nunca é alterada.
    """
    partes = []
    for doente, d in df_unico.groupby("doente_id"):
        s = (d.set_index("timestamp")["glicose_mg_dl"]
             .astype(float).asfreq(FREQ))
        g = s.rename("glicose_observada").to_frame()
        g.insert(0, "doente_id", doente)
        partes.append(g.reset_index())
    return pd.concat(partes, ignore_index=True)


def tratar_gaps(grelha: pd.DataFrame
                ) -> tuple[pd.DataFrame, list[str]]:
    """Cria glicose_analitica a partir de glicose_observada

    Regra conservadora e verificável: interpola-se (linearmente no tempo)
    apenas lacunas INTERIORES com no máximo 3 posições consecutivas em falta
    (<= 15 min). Lacunas maiores ficam integralmente NaN: pode ter havido
    remoção do sensor ou falha técnica e não se inventa trajetória.
    """
    grelha = grelha.copy()
    analitica = []
    for _, d in grelha.groupby("doente_id", sort=False):
        obs = d.set_index("timestamp")["glicose_observada"]
        em_falta = obs.isna()
        id_corrida = (em_falta != em_falta.shift()).cumsum()
        tam_corrida = em_falta.groupby(id_corrida).transform("size")
        candidatos = em_falta & (tam_corrida <= MAX_POSICOES_INTERPOLAVEIS)
        interp = obs.interpolate(method="time", limit_area="inside")
        ana = obs.copy()
        ana[candidatos] = interp[candidatos]
        analitica.append(ana.to_numpy())
    grelha["glicose_analitica"] = np.concatenate(analitica)
    grelha["interpolada"] = (grelha["glicose_observada"].isna()
                             & grelha["glicose_analitica"].notna())

    n = len(grelha)
    n_obs = int(grelha["glicose_observada"].notna().sum())
    n_nan_antes = n - n_obs
    n_interp = int(grelha["interpolada"].sum())
    n_nan_depois = int(grelha["glicose_analitica"].isna().sum())

    # Dimensão das lacunas que ficaram por preencher
    L = _titulo("4. REGULARIZAÇÃO E TRATAMENTO DE GAPS (Tarefas 4-5)")
    L.append(f"Posições na grelha de 5 min              : {n}")
    L.append(f"Medições únicas (após duplicados)        : {n_obs}")
    L.append(f"Posições introduzidas pela regularização : {n_nan_antes}")
    L.append(f"Missingness ANTES da regra de interpolação: "
             f"{n_nan_antes} ({n_nan_antes / n:.2%})")
    L.append(f"Regra: interpolação linear no tempo, só lacunas interiores "
             f"de ate {MAX_POSICOES_INTERPOLAVEIS} posições "
             f"(<= {MAX_POSICOES_INTERPOLAVEIS * PASSO_MIN} min).")
    L.append(f"Valores interpolados                     : {n_interp}")
    L.append(f"Valores que permanecem NaN               : {n_nan_depois}")
    L.append(f"Missingness DEPOIS da regra              : "
             f"{n_nan_depois} ({n_nan_depois / n:.2%})")
    por_doente = grelha.groupby("doente_id").agg(
        grelha=("glicose_observada", "size"),
        observadas=("glicose_observada", "count"),
        interpoladas=("interpolada", "sum"),
        nan_final=("glicose_analitica", lambda s: int(s.isna().sum())))
    L.append("Por doente (grelha / observadas / interpoladas / NaN final):")
    for doente, r in por_doente.iterrows():
        L.append(f"  {doente}: {r['grelha']} / {r['observadas']} / "
                 f"{int(r['interpoladas'])} / {r['nan_final']}")
    L.append("glicose_observada permanece inalterada; interpolação só em "
             "glicose_analitica. O target NUNCA usa valores interpolados.")
    return grelha, L


# ---------------------------------------------------------------------------
# Resumo horário
# ---------------------------------------------------------------------------

def resumir_por_hora(grelha: pd.DataFrame) -> pd.DataFrame:
    """Downsampling (reduzir dados) horário da glicose analítica, por doente.

    Convenção: inte [HH:00, HH+1:00) identificados pelo instante inicial
    """
    linhas = []
    for doente, d in grelha.groupby("doente_id"):
        d = d.set_index("timestamp")
        r = d["glicose_analitica"].resample("1h", label="left", closed="left")
        res = r.agg(["mean", "min", "max", "count"])
        res["n_obs_reais"] = d["glicose_observada"].resample(
            "1h", label="left", closed="left").count()
        res["n_posicoes_grelha"] = d["glicose_analitica"].resample(
            "1h", label="left", closed="left").size()
        res.insert(0, "doente_id", doente)
        linhas.append(res.reset_index())
    out = pd.concat(linhas, ignore_index=True)
    out = out[["doente_id"] + [c for c in out.columns if c != "doente_id"]]
    out = out.rename(columns={
        "timestamp": "hora_inicio", "mean": "glicose_media",
        "min": "glicose_min", "max": "glicose_max",
        "count": "n_obs_validas"})
    out["glicose_media"] = out["glicose_media"].round(2)
    return out


# ---------------------------------------------------------------------------
# Features temporais(passado e presente)
# ---------------------------------------------------------------------------

def criar_features_temporais(grelha: pd.DataFrame) -> pd.DataFrame:
    """Features a partir de glicose_analitica, sempre dentro de cada doente.

    * lags: shift(k) sobre a grelha REGULAR -> k posições = 5k minutos.
      Aplicado por doente, para não atravessar a fronteira entre indivíduos.
    * janelas: rolling('15min') terminada em t (closed='right'), nunca
      centrada. min_periods=3 exige as 3 leituras da janela: o início de cada
      série e as zonas após lacunas longas ficam NaN, não são preenchidas.
    * ewm: adjust=False só usa passado e presente; fica NaN onde a janela
      de 15 min está incompleta (evita arrastar estado antigo após um gap).
    """
    partes = []
    for _, d in grelha.groupby("doente_id", sort=False):
        d = d.copy()
        s = d.set_index("timestamp")["glicose_analitica"]
        d["glicose_atual"] = s.to_numpy()
        d["glicose_lag_5min"] = s.shift(1).to_numpy()
        d["glicose_lag_10min"] = s.shift(2).to_numpy()
        d["glicose_lag_15min"] = s.shift(3).to_numpy()
        d["delta_5min"] = d["glicose_atual"] - d["glicose_lag_5min"]
        roll = s.rolling("15min", min_periods=JANELA_MIN_PERIODOS)
        d["media_movel_15min"] = roll.mean().to_numpy()
        # apply com np.std (ddof=1): o rolling().std() incremental do pandas
        # deixa ruído ~1e-7 onde o desvio exato é 0 ou seja leituras iguais
        d["desvio_padrao_movel_15min"] = roll.apply(
            lambda a: np.std(a, ddof=1), raw=True).to_numpy()
        ewm = s.ewm(span=EWM_SPAN, adjust=False,
                    min_periods=JANELA_MIN_PERIODOS).mean().to_numpy()
        d["ewm_span6"] = np.where(d["media_movel_15min"].notna(), ewm, np.nan)
        partes.append(d)
    return pd.concat(partes, ignore_index=True)


# ---------------------------------------------------------------------------
# Variável -- alvo
# ---------------------------------------------------------------------------

def criar_target(df: pd.DataFrame) -> pd.DataFrame:
    """hipoglicemia_30min a partir de glicose_OBSERVADA em t+30 min.

    Não se usa glicose interpolada para fabricar um rótulo futuro: sem
    medição real exatamente 6 posições à frente, o alvo fica NaN.
    shift(-6) por doente desloca valores (não o índice) e respeita a grelha.
    """
    df = df.copy()
    futuro = df.groupby("doente_id")["glicose_observada"].shift(-HORIZONTE_POS)
    df["glicose_observada_t30"] = futuro
    df[TARGET] = np.where(futuro.isna(), np.nan,
                          (futuro < LIMIAR_HIPO).astype(float))
    return df


# ---------------------------------------------------------------------------
# Dataset de modelação, X e y
# ---------------------------------------------------------------------------

def construir_dataset_modelacao(df: pd.DataFrame
                                ) -> tuple[pd.DataFrame, list[str]]:
    """Seleciona linhas elegíveis, quantificando cada exclusão por motivo.

    Auditoria de leakage (Tarefa 10): glicose_atual exige leitura REAL em t.
    Assim, qualquer valor interpolado numa janela terminada em t foi
    calculado entre leituras reais <= t; nunca entra uma leitura posterior.
    """
    n0 = len(df)
    restante = df
    L = _titulo("6. ELEGIBILIDADE PARA MODELAÇÃO (Tarefas 10-11)")
    L.append(f"Posições na grelha                              : {n0}")

    def excluir(mask: pd.Series, motivo: str) -> None:
        nonlocal restante
        n = int(mask.sum())
        L.append(f"  - excluídas: {motivo:<45}: {n}")
        restante = restante[~mask]

    excluir(restante["glicose_observada"].isna(),
            "sem glicose observada em t")
    excluir(restante["glicose_observada"] < LIMIAR_HIPO,
            f"glicose atual < {LIMIAR_HIPO} (já hipoglicémica)")
    excluir(restante[TARGET].isna(), "sem observação real em t+30min")

    cols_feat = FEATURES_TEMPORAIS
    sem_feat = restante[cols_feat].isna().any(axis=1)
    L.append(f"  - excluídas: {'features mínimas em falta':<45}: "
             f"{int(sem_feat.sum())}")
    for c in cols_feat:
        n = int(restante[c].isna().sum())
        if n:
            L.append(f"        (NaN em {c}: {n})")
    restante = restante[~sem_feat]

    L.append(f"Observações elegíveis                           : "
             f"{len(restante)}")
    L.append(f"Total excluído                                  : "
             f"{n0 - len(restante)}")
    prev = restante[TARGET].mean()
    L.append(f"Prevalência de {TARGET}: {prev:.2%} "
             f"({int(restante[TARGET].sum())} positivos)")

    cols = (["doente_id", "timestamp"] + cols_feat
            + ["media_movel_15min", "ewm_span6", TARGET])
    cols = list(dict.fromkeys(cols))
    modelacao = restante[cols].copy()
    modelacao[TARGET] = modelacao[TARGET].astype(int)
    modelacao = modelacao.sort_values(["doente_id", "timestamp"]).reset_index(
        drop=True)
    L.append(f"ewm_span6 (extra, não usada nos modelos): span={EWM_SPAN}, "
             "adjust=False, só passado/presente.")
    return modelacao, L


def construir_X_y(modelacao: pd.DataFrame
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """X (basal e temporal) e y explícitos, sem doente_id, timestamp ou alvo."""
    X_basal = modelacao[FEATURES_BASAL].copy()
    X_temporal = modelacao[FEATURES_TEMPORAIS].copy()
    y = modelacao[TARGET].copy()
    for X in (X_basal, X_temporal):
        proibidas = {TARGET, "doente_id", "timestamp"} & set(X.columns)
        if proibidas:
            raise ErroPipeline(f"Colunas proibidas em X: {proibidas}")
    return X_basal, X_temporal, y


# ---------------------------------------------------------------------------
# Divisão temporal treino/teste (SPLIT)
# ---------------------------------------------------------------------------

def separar_treino_teste_temporal(modelacao: pd.DataFrame
                                  ) -> tuple[pd.Index, pd.Index, pd.DataFrame]:
    """70% iniciais de cada doente para treino e 30% finais para teste.

    a partição é determinada pela ordem temporal. Devolve os
    índices (partilhados pelos dois modelos) e os timestamps de fronteira
    """
    idx_treino, idx_teste, fronteiras = [], [], []
    for doente, d in modelacao.groupby("doente_id"):
        d = d.sort_values("timestamp")
        n_tr = int(np.floor(FRACAO_TREINO * len(d)))
        if n_tr < 1 or len(d) - n_tr < 1:
            raise ErroPipeline(
                f"Doente {doente}: observações elegíveis insuficientes "
                f"({len(d)}) para separar treino e teste.")
        idx_treino.extend(d.index[:n_tr])
        idx_teste.extend(d.index[n_tr:])
        fronteiras.append({
            "doente_id": doente, "n_treino": n_tr,
            "n_teste": len(d) - n_tr,
            "ultimo_treino": d["timestamp"].iloc[n_tr - 1],
            "primeiro_teste": d["timestamp"].iloc[n_tr]})
    return (pd.Index(idx_treino), pd.Index(idx_teste),
            pd.DataFrame(fronteiras))


# ---------------------------------------------------------------------------
# Modelação
# ---------------------------------------------------------------------------

def criar_pipeline() -> Pipeline:
    """StandardScaler + regressão logística, parâmetros simples.

    O scaler é ajustado só no treino (da fit do Pipeline) e apenas aplicado ao
    teste (predict), evitando fuga de desvio-padrão do teste.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=1000,
                                      random_state=RANDOM_STATE)),
    ])


def ajustar_modelos(X_basal, X_temporal, y, idx_treino) -> dict:
    y_tr = y.loc[idx_treino]
    if y_tr.nunique() < 2:
        raise ErroPipeline("O treino só contém uma classe.")
    modelos = {}
    for nome, X in (("basal", X_basal), ("temporal", X_temporal)):
        pipe = criar_pipeline()
        pipe.fit(X.loc[idx_treino], y_tr)
        modelos[nome] = pipe
    return modelos


# ---------------------------------------------------------------------------
# Avaliação
# ---------------------------------------------------------------------------

def _metricas(y_true, y_pred, proba) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensibilidade": tp / (tp + fn) if (tp + fn) else float("nan"),
        "especificidade": tn / (tn + fp) if (tn + fp) else float("nan"),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "auc": roc_auc_score(y_true, proba),
    }


def avaliar_modelos(modelos, X_basal, X_temporal, y, modelacao,
                    idx_teste) -> tuple[dict, pd.DataFrame]:
    y_te = y.loc[idx_teste]
    if y_te.nunique() < 2:
        raise ErroPipeline("O teste só contém uma classe: sensibilidade ou "
                           "especificidade indefinidas.")
    previsoes = modelacao.loc[idx_teste, ["doente_id", "timestamp"]].copy()
    previsoes["y_verdadeiro"] = y_te
    resultados = {}
    for nome, X in (("basal", X_basal), ("temporal", X_temporal)):
        pipe = modelos[nome]
        pred = pipe.predict(X.loc[idx_teste])  # classe (limiar 0.5)
        proba = pipe.predict_proba(X.loc[idx_teste])[:, 1]  # P(classe 1)
        previsoes[f"previsao_{nome}"] = pred
        previsoes[f"proba_{nome}"] = proba.round(6)
        resultados[nome] = _metricas(y_te, pred, proba)
    return resultados, previsoes.reset_index(drop=True)


def matriz_para_df(m: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [[m["TN"], m["FP"]], [m["FN"], m["TP"]]],
        index=["real_0", "real_1"], columns=["previsto_0", "previsto_1"])


def escrever_resumo_modelos(resultados, y, idx_treino, idx_teste,
                            fronteiras, modelos, previsoes,
                            caminho: Path) -> None:
    y_tr, y_te = y.loc[idx_treino], y.loc[idx_teste]
    b, t = resultados["basal"], resultados["temporal"]
    L = ["RESUMO DOS MODELOS - Caso #3 (CGM)", "=" * 60, ""]
    L.append(f"Alvo: {TARGET} (1 = glicose < {LIMIAR_HIPO} mg/dL em t+30 min; "
             f"só linhas com glicose atual >= {LIMIAR_HIPO}).")
    L.append("Modelo basal   : " + ", ".join(FEATURES_BASAL))
    L.append("Modelo temporal: " + ", ".join(FEATURES_TEMPORAIS))
    L.append("Pipeline: StandardScaler + LogisticRegression "
             f"(max_iter=1000, limiar 0.5, random_state={RANDOM_STATE}).")
    L += _titulo("Desenho treino/teste (temporal, por doente)")
    L.append(f"Treino: {len(y_tr)} observações | prevalência "
             f"{y_tr.mean():.2%} ({int(y_tr.sum())} positivos)")
    L.append(f"Teste : {len(y_te)} observações | prevalência "
             f"{y_te.mean():.2%} ({int(y_te.sum())} positivos)")
    L.append("Fronteiras por doente (último treino | primeiro teste):")
    for _, r in fronteiras.iterrows():
        L.append(f"  {r['doente_id']}: treino={r['n_treino']} "
                 f"(até {r['ultimo_treino']}) | teste={r['n_teste']} "
                 f"(desde {r['primeiro_teste']})")
    L += _titulo("Métricas no conjunto de teste")
    L.append(f"{'':<16}{'Basal':>12}{'Temporal':>12}")
    for chave, nome in [("accuracy", "Accuracy"),
                        ("sensibilidade", "Sensibilidade"),
                        ("especificidade", "Especificidade")]:
        L.append(f"{nome:<16}{b[chave]:>12.4f}{t[chave]:>12.4f}")
    for chave in ["TP", "FP", "FN", "TN"]:
        L.append(f"{chave:<16}{b[chave]:>12d}{t[chave]:>12d}")
    L.append(f"{'AUC (compl.)':<16}{b['auc']:>12.4f}{t['auc']:>12.4f}")
    L += _titulo("Comparação automática")

    def comparar(chave: str, nome: str) -> str:
        if np.isclose(b[chave], t[chave]):
            return f"{nome}: idêntica nos dois modelos ({b[chave]:.4f})."
        melhor = "temporal" if t[chave] > b[chave] else "basal"
        return (f"{nome}: maior no modelo {melhor} "
                f"(basal {b[chave]:.4f} vs temporal {t[chave]:.4f}).")

    L.append(comparar("sensibilidade", "Sensibilidade"))
    L.append(comparar("especificidade", "Especificidade"))
    L.append(f"Falsos negativos: basal {b['FN']} vs temporal {t['FN']} "
             f"(de {int(y_te.sum())} eventos positivos no teste).")
    L.append("")
    L.append("Cautelas: o teste são observações POSTERIORES dos mesmos "
             "doentes, não doentes novos; a amostra é pequena (8 doentes, "
             "~24 h cada); as diferenças devem ser lidas com prudência e "
             "não demonstram validação clínica. Projeto pedagógico.")
    coefs = modelos["temporal"].named_steps["logreg"].coef_[0]
    L += _titulo("Coeficientes padronizados do modelo temporal")
    for nome, c in zip(FEATURES_TEMPORAIS, coefs):
        L.append(f"  {nome:<28}{c:>9.4f}")

    # Exploração ADICIONAL, separada do resultado principal (limiar 0.5)
    # O limiar é fixado a priori como a prevalência do TREINO (não é afinado no teste), apenas para mostrar o efeito do limiar numa classe rara
    limiar = float(y_tr.mean())
    L += _titulo(f"Exploração adicional (não é o resultado principal): "
                 f"limiar = prevalência do treino = {limiar:.3f}")
    for nome in ("basal", "temporal"):
        pred = (previsoes[f"proba_{nome}"] >= limiar).astype(int)
        m = _metricas(y_te.to_numpy(), pred.to_numpy(),
                      previsoes[f"proba_{nome}"].to_numpy())
        L.append(f"  {nome:<9} sens={m['sensibilidade']:.4f} "
                 f"esp={m['especificidade']:.4f} acc={m['accuracy']:.4f} "
                 f"TP={m['TP']} FP={m['FP']} FN={m['FN']} TN={m['TN']}")
    L.append("  (Com a classe positiva rara, o limiar 0.5 raramente prevê "
             "positivos; a AUC acima não depende do limiar.)")
    caminho.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Análise temporal adicional (rolling por linhas vs por duração)
# ---------------------------------------------------------------------------

def analise_temporal_adicional(df_unico: pd.DataFrame, caminho: Path) -> None:
    """Compara rolling(3) com rolling('15min') numa série IRREGULAR.

    Escolhe-se o doente com mais intervalos diferentes de 5 min, não cria
    nenhum classificador: demonstra que janelas por nº de observações e por
    duração só coincidem quando a frequência é fixa.
    """
    dif = df_unico.groupby("doente_id")["timestamp"].diff().dt.total_seconds() / 60
    irregulares = (dif.notna() & (dif != PASSO_MIN)).groupby(
        df_unico["doente_id"]).sum()
    doente = irregulares.idxmax()
    s = (df_unico[df_unico.doente_id == doente]
         .set_index("timestamp")["glicose_mg_dl"].astype(float))
    por_obs = s.rolling(3, min_periods=1).mean()
    por_tempo = s.rolling("15min", min_periods=1).mean()
    d = (por_obs - por_tempo).abs()
    difere = d > 1e-9
    L = ["ANÁLISE TEMPORAL ADICIONAL (Tarefa 20)", "=" * 60, "",
         f"Doente analisado: {doente} (série original, sem grelha; "
         f"{int(irregulares[doente])} intervalos diferentes de 5 min).",
         "Comparação: rolling(3) [3 linhas] vs rolling('15min') [duração].",
         f"Posições da série               : {len(s)}",
         f"Posições com resultados distintos: {int(difere.sum())}",
         f"Diferença máxima absoluta        : {d.max():.2f} mg/dL", ""]
    if difere.any():
        L.append("Exemplos (instante, rolling(3), rolling('15min')):")
        for ts in list(d[difere].sort_values(ascending=False).index[:5]):
            L.append(f"  {ts}: {por_obs[ts]:.2f} | {por_tempo[ts]:.2f}")
    L += ["",
          "Interpretação: após uma lacuna, rolling(3) continua a misturar "
          "leituras de há mais de 15 min (janela por nº de linhas), enquanto "
          "rolling('15min') só inclui o que cabe na duração. Na grelha "
          "regular de 5 min as duas coincidem, por isso as features usam "
          "rolling('15min') com min_periods=3.",
          "Informação perdida/suavizada: a média móvel suaviza picos e "
          "descidas rápidas; por isso não substitui a série original."]
    caminho.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Validação do pipeline
# ---------------------------------------------------------------------------

def validar_pipeline(grelha, df_features, modelacao, X_basal, X_temporal,
                     y, idx_treino, idx_teste) -> list[str]:
    """Verificações estruturais: falha de forma compreensível se alguma
    condição essencial não se verificar."""
    def exigir(cond: bool, msg: str) -> None:
        if not cond:
            raise ErroPipeline(f"Validação falhou: {msg}")

    #  timestamps ordenados e únicos por doente, grelha de 5 min
    for doente, d in grelha.groupby("doente_id"):
        exigir(d["timestamp"].is_monotonic_increasing and
               d["timestamp"].is_unique,
               f"timestamps não ordenados/únicos em {doente}")
        passos = d["timestamp"].diff().dropna()
        exigir((passos == pd.Timedelta(FREQ)).all(),
               f"grelha de 5 min quebrada em {doente}")

    #  lags iniciais NaN ( as 3 primeiras posições de cada doente)
    for _, d in df_features.groupby("doente_id"):
        exigir(d["glicose_lag_5min"].iloc[:1].isna().all() and
               d["glicose_lag_10min"].iloc[:2].isna().all() and
               d["glicose_lag_15min"].iloc[:3].isna().all(),
               "lags iniciais deveriam ser NaN")

    #  alvo ausente sem observação real em t+30 (verificação independente por lookup de timestamp, não por shift)
    obs = grelha.set_index(["doente_id", "timestamp"])["glicose_observada"]
    alvo = df_features.set_index(["doente_id", "timestamp"])[TARGET]
    chaves = pd.MultiIndex.from_arrays([
        df_features["doente_id"],
        df_features["timestamp"] + pd.Timedelta(minutes=HORIZONTE_MIN)])
    futuro = obs.reindex(chaves).to_numpy()
    esperado_nan = np.isnan(futuro)
    exigir((alvo.isna().to_numpy() == esperado_nan).all(),
           "target presente/ausente inconsistente com t+30 observado")
    ok = ~esperado_nan
    exigir(((futuro[ok] < LIMIAR_HIPO).astype(float)
            == alvo.to_numpy()[ok]).all(), "valor do target incorreto")

    #  nenhuma feature usa o futuro: recomputar só com dados <= t
    amostra = modelacao.merge(
        grelha[["doente_id", "timestamp", "glicose_analitica"]],
        on=["doente_id", "timestamp"], how="left")
    serie = grelha.set_index(["doente_id", "timestamp"])["glicose_analitica"]
    for _, r in amostra.iterrows():
        t0 = r["timestamp"]
        janela = [serie.get((r["doente_id"], t0 - pd.Timedelta(minutes=m)),
                            np.nan) for m in (0, 5, 10)]
        exigir(np.isclose(np.mean(janela), r["media_movel_15min"]) and
               np.isclose(np.std(janela, ddof=1),
                          r["desvio_padrao_movel_15min"]) and
               np.isclose(janela[1], r["glicose_lag_5min"]) and
               np.isclose(janela[0] - janela[1], r["delta_5min"]),
               f"feature inconsistente com 'só passado' em "
               f"{r['doente_id']} {t0}")

    #  X e y alinhados mesma população nos dois modelos
    exigir(len(X_basal) == len(X_temporal) == len(y),
           "X e y com nº de observações diferente")
    exigir(X_basal.index.equals(X_temporal.index), "populações diferentes")
    exigir(TARGET not in X_temporal.columns, "alvo dentro de X")

    #  teste posterior ao treino, por cada doente
    for doente, d in modelacao.groupby("doente_id"):
        tr = d.index.intersection(idx_treino)
        te = d.index.intersection(idx_teste)
        exigir(modelacao.loc[tr, "timestamp"].max()
               < modelacao.loc[te, "timestamp"].min(),
               f"teste não é posterior ao treino em {doente}")
    exigir(len(idx_treino.intersection(idx_teste)) == 0,
           "treino e teste sobrepõem-se")

    return ["", "VALIDAÇÃO FINAL (secção 26): todas as verificações "
            "passaram (ordem, grelha 5 min, lags iniciais, alvo vs t+30, "
            "features só com passado, X/y, treino < teste)."]


# ---------------------------------------------------------------------------
# Exportação
# ---------------------------------------------------------------------------

def exportar_resultados(resumo_temporal: list[str], horario, modelacao,
                        previsoes, resultados) -> None:
    PASTA_OUTPUTS.mkdir(parents=True, exist_ok=True)
    cab = ["RESUMO TEMPORAL - Caso #3 (CGM)", "=" * 60]
    (PASTA_OUTPUTS / "resumo_temporal.txt").write_text(
        "\n".join(cab + resumo_temporal) + "\n", encoding="utf-8")
    horario.to_csv(PASTA_OUTPUTS / "resumo_horario.csv", index=False)
    modelacao.to_csv(PASTA_OUTPUTS / "dataset_modelacao.csv", index=False)
    previsoes.to_csv(PASTA_OUTPUTS / "previsoes_teste.csv", index=False)
    for nome in ("basal", "temporal"):
        matriz_para_df(resultados[nome]).to_csv(
            PASTA_OUTPUTS / f"matriz_confusao_{nome}.csv")


OUTPUTS_OBRIGATORIOS = [
    "resumo_temporal.txt", "resumo_horario.csv", "dataset_modelacao.csv",
    "previsoes_teste.csv", "matriz_confusao_basal.csv",
    "matriz_confusao_temporal.csv", "resumo_modelos.txt",
]


def verificar_outputs() -> None:
    em_falta = [f for f in OUTPUTS_OBRIGATORIOS
                if not (PASTA_OUTPUTS / f).exists()
                or (PASTA_OUTPUTS / f).stat().st_size == 0]
    if em_falta:
        raise ErroPipeline(f"Outputs obrigatórios em falta: {em_falta}")


def main() -> int:
    try:
        bruto = carregar_dados()
        estava_ordenado = bool(
            pd.to_datetime(bruto["timestamp"], errors="coerce")
            .groupby(bruto["doente_id"])
            .apply(lambda s: s.is_monotonic_increasing).all())
        df, n_invalidos = validar_timestamps(bruto)
        df = ordenar_observacoes(df)
        rel = auditar_dados(df, n_invalidos, estava_ordenado)

        df_unico, l = resolver_timestamps_duplicados(df)
        rel += l
        rel += analisar_regularidade(df)

        grelha, l = tratar_gaps(regularizar_series(df_unico))
        rel += l
        horario = resumir_por_hora(grelha)

        feats = criar_target(criar_features_temporais(grelha))
        modelacao, l = construir_dataset_modelacao(feats)
        rel += l
        X_basal, X_temporal, y = construir_X_y(modelacao)

        idx_tr, idx_te, fronteiras = separar_treino_teste_temporal(modelacao)
        rel += validar_pipeline(grelha, feats, modelacao, X_basal,
                                X_temporal, y, idx_tr, idx_te)

        modelos = ajustar_modelos(X_basal, X_temporal, y, idx_tr)
        resultados, previsoes = avaliar_modelos(
            modelos, X_basal, X_temporal, y, modelacao, idx_te)

        exportar_resultados(rel, horario, modelacao, previsoes, resultados)
        escrever_resumo_modelos(resultados, y, idx_tr, idx_te, fronteiras,
                                modelos, previsoes,
                                PASTA_OUTPUTS / "resumo_modelos.txt")
        analise_temporal_adicional(
            df_unico, PASTA_OUTPUTS / "analise_adicional.txt")
        verificar_outputs()
    except ErroPipeline as erro:
        # Interrupção controlada, sem esconder o problema (secção 31).
        print(f"ERRO: {erro}", file=sys.stderr)
        return 1

    print("Pipeline concluído. Outputs em:", PASTA_OUTPUTS.name + "/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
