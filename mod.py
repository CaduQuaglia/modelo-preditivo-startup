# Modelo de Classificação de Startups - Versão Simplificada
# Objetivo: Prever se uma startup será bem-sucedida com base em características como financiamento, marcos e localização.

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# Configurações iniciais
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Carregando os dados
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

ID_COL = 'id'
TARGET = 'labels'

# Preparando as colunas de features
cols = [c for c in train.columns if c not in [ID_COL, TARGET]]
combined = pd.concat([train[cols], test[cols]], axis=0, ignore_index=True)

# Identificando colunas numéricas e categóricas
num_cols = combined.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in cols if c not in num_cols]

# Tratando valores ausentes em colunas relacionadas à idade
age_cols = [c for c in num_cols if 'age_' in c]
for c in age_cols:
    combined[c] = combined[c].fillna(combined[c].median())

# Criando features de duração (diferença entre primeiro e último evento)
if 'age_first_funding_year' in combined.columns and 'age_last_funding_year' in combined.columns:
    combined['funding_years_span'] = combined['age_last_funding_year'] - combined['age_first_funding_year']
    num_cols.append('funding_years_span')
    
if 'age_first_milestone_year' in combined.columns and 'age_last_milestone_year' in combined.columns:
    combined['milestone_years_span'] = combined['age_last_milestone_year'] - combined['age_first_milestone_year']
    num_cols.append('milestone_years_span')

# Aplicando transformação logarítmica em colunas com distribuição assimétrica
skew_cols = ['funding_total_usd', 'relationships', 'milestones', 'funding_rounds']
for c in skew_cols:
    if c in combined.columns:
        combined[c] = combined[c].fillna(0)
        combined[c + '_log1p'] = np.log1p(combined[c])
        num_cols.append(c + '_log1p')

# Preenchendo valores ausentes nas colunas numéricas restantes
for c in num_cols:
    if c in combined.columns:
        combined[c] = combined[c].fillna(combined[c].median())

# Processando colunas categóricas
for c in cat_cols:
    combined[c] = combined[c].astype(str).str.strip().str.lower().fillna('missing')
    combined[c] = combined[c].apply(lambda x: x if len(x) < 80 else x[:80])

# Codificando colunas categóricas como numéricas
for c in cat_cols:
    combined[c], _ = pd.factorize(combined[c])

# Separando novamente os conjuntos de treino e teste
train_feats = combined.iloc[:len(train)].reset_index(drop=True)
test_feats = combined.iloc[len(train):].reset_index(drop=True)

X = train_feats.copy()
y = train[TARGET].values
X_test = test_feats.copy()

feature_cols = [c for c in X.columns if c != ID_COL]
print('Número de features:', len(feature_cols))

# Configuração da validação cruzada
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

# Inicializando arrays para armazenar previsões
oof_preds = np.zeros(len(X))
test_preds = np.zeros(len(X_test))
best_thresholds = []

# Treinamento com validação cruzada
for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
    print(f'\nTreinando Fold {fold+1}')
    X_tr, X_val = X.iloc[tr_idx][feature_cols], X.iloc[val_idx][feature_cols]
    y_tr, y_val = y[tr_idx], y[val_idx]

    # Usando RandomForest como modelo base
    model = RandomForestClassifier(
        n_estimators=1000, 
        random_state=RANDOM_STATE + fold, 
        n_jobs=-1, 
        class_weight='balanced'
    )
    model.fit(X_tr, y_tr)
    
    # Fazendo previsões
    val_pred = model.predict_proba(X_val)[:, 1]
    test_pred = model.predict_proba(X_test[feature_cols])[:, 1]

    # Armazenando previsões
    oof_preds[val_idx] = val_pred
    test_preds += test_pred / n_splits

    # Otimizando threshold para melhor F1-score
    thresholds = np.linspace(0.01, 0.99, 99)
    f1_scores = [f1_score(y_val, (val_pred > t).astype(int)) for t in thresholds]
    best_t = thresholds[np.argmax(f1_scores)]
    best_thresholds.append(best_t)

    # Métricas do fold
    auc = roc_auc_score(y_val, val_pred)
    f1_05 = f1_score(y_val, (val_pred > 0.5).astype(int))
    best_f1 = max(f1_scores)
    print(f'Fold {fold+1} AUC: {auc:.4f} F1@0.5: {f1_05:.4f} Melhor Threshold: {best_t:.2f} Melhor F1: {best_f1:.4f}')

# Métricas finais
cv_auc = roc_auc_score(y, oof_preds)
overall_best_thr = np.mean(best_thresholds)
cv_f1_05 = f1_score(y, (oof_preds > 0.5).astype(int))
cv_f1_best = f1_score(y, (oof_preds > overall_best_thr).astype(int))

print('\nMétricas Finais:')
print(f'AUC: {cv_auc:.4f}')
print(f'F1@0.5: {cv_f1_05:.4f}')
print(f'F1@Melhor Threshold ({overall_best_thr:.2f}): {cv_f1_best:.4f}')

# Salvando previsões out-of-fold
pd.DataFrame({ID_COL: train[ID_COL].values, 'oof_pred': oof_preds, 'label': y}).to_csv('oof_preds_simples.csv', index=False)

# Criando arquivo de submissão
sub = pd.DataFrame({ID_COL: test[ID_COL].values, 'labels': (test_preds > overall_best_thr).astype(int)})
sub.to_csv('submission_simples.csv', index=False)
print(f'\nArquivo de submissão salvo com {len(sub)} linhas')