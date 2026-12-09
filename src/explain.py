import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier


def transform_df(pipe, X):
    """Run the fitted preprocessor and return a DataFrame with readable column names."""
    prep = pipe.named_steps["prep"]
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    return pd.DataFrame(prep.transform(X), columns=names, index=X.index)


def build_explainer(pipe, X_background):
    model = pipe.named_steps["model"]
    if isinstance(model, XGBClassifier):
        return shap.TreeExplainer(model)
    return shap.LinearExplainer(model, transform_df(pipe, X_background))


def shap_values(explainer, Xt):
    sv = explainer(Xt)
    vals = np.array(sv.values)
    if vals.ndim == 3:          # some models return one set of values per class
        vals = vals[:, :, 1]
    return sv, vals


def group_to_original(vals, feature_names, original_columns):
    """Sum SHAP values of one-hot columns back into their original feature
    (e.g. Contract_Month-to-month + Contract_One year + ... -> Contract)."""
    cols = sorted(original_columns, key=len, reverse=True)

    def to_orig(name):
        for c in cols:
            if name == c or name.startswith(c + "_"):
                return c
        return name

    df = pd.DataFrame(vals, columns=feature_names)
    return df.T.groupby(to_orig).sum().T


def top_reasons(grouped_row, raw_row, k=3):
    
    """The k features pushing this customer's churn score up the most."""
    pos = grouped_row[grouped_row > 0].sort_values(ascending=False).head(k)
    return [(feat, raw_row[feat], round(float(v), 3)) for feat, v in pos.items()]