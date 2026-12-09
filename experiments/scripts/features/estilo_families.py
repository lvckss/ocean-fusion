"""Prespecified, disjoint families for interpreting the existing 85 columns.

These are descriptive categories, fixed before inspecting validation SHAP.
They do not add features and are not used to select models or columns.
"""

from features.estilo_dataset import COLUMNS

FAMILIES = {
    'pronombres': ['a_i','a_we','a_you','b_i','b_we','b_you','b_they','b_shehe'],
    'negacion': ['a_neg','b_neg'],
    'cognicion_tiempo': ['a_tent','a_cert','b_tent','b_cert','b_think','b_past','b_future'],
    'emocion_salud_mental': ['a_posemo','a_negemo','b_mh','b_lonely','b_tired','b_anger','b_sad','b_fear','b_joy','b_love'],
    'interaccion_informal': ['a_swear','a_social','b_thank','b_sorry','b_polite','b_agree','b_disagree','b_lol','b_swear','b_friends','b_family','b_romance','b_party'],
    'temas_intereses': ['a_work','a_game','a_art','b_religion','b_politics','b_science','b_arts','b_phil','b_games','b_sport','b_school','b_work','b_money','b_plan','b_lazy','b_body','b_health'],
    'mbti': ['a_mbti','b_mb_I','b_mb_E','b_mb_N','b_mb_S','b_mb_F','b_mb_T','b_mb_J','b_mb_P'],
    'puntuacion_citas': ['excl','q','ell','comma','quote'],
    'mayusculas': ['caps','lowi','allcaps'],
    'longitud_vocabulario': ['wlen','ttr'],
    'emoticonos': ['emo'],
    'digitos': ['digit'],
    'enlaces': ['url'],
    'longitud_posts': ['pl_mean','pl_med','pl_short','pl_long'],
    'volumen': ['loglen','logcnt'],
}
FEATURE_FAMILY = {feature: family for family, features in FAMILIES.items() for feature in features}
assert len(FEATURE_FAMILY) == sum(map(len,FAMILIES.values())) == 85
assert set(FEATURE_FAMILY) == set(COLUMNS)
