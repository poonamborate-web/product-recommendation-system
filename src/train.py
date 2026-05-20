# =========================================================
# IMPORT LIBRARIES
# =========================================================

import pandas as pd
import numpy as np
import pickle
import os

from scipy.sparse import coo_matrix

from implicit.als import AlternatingLeastSquares
from implicit.bpr import BayesianPersonalizedRanking

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler


# =========================================================
# CREATE FOLDERS
# =========================================================

os.makedirs("../models", exist_ok=True)
os.makedirs("../output", exist_ok=True)


# =========================================================
# LOAD DATA
# =========================================================

print("LOADING DATA...")

df = pd.read_excel(
    "../data/als_recom.xlsx"
)

city_tier = pd.read_excel(
    "../data/city_tier_mapping.xlsx"
)

print("DATA LOADED")


# =========================================================
# CLEAN CITY
# =========================================================

df['city'] = (
    df['city']
    .astype(str)
    .str.upper()
    .str.strip()
)

city_tier['city'] = (
    city_tier['city']
    .astype(str)
    .str.upper()
    .str.strip()
)

city_tier = city_tier.drop_duplicates(
    subset=['city']
)

df = df.merge(
    city_tier[['city', 'tier']],
    on='city',
    how='left'
)


# =========================================================
# DATATYPE FIX
# =========================================================

df['customer_no'] = df['customer_no'].astype(str)

df['product_id'] = df['product_id'].astype(str)

df['order_date'] = pd.to_datetime(
    df['order_date']
)


# =========================================================
# REMOVE NULLS
# =========================================================

df = df.dropna(subset=[
    'customer_no',
    'product_id',
    'product_name',
    'c_category',
    'base_price',
    'customer_abv',
    'interaction_score',
    'order_date'
])


# =========================================================
# NUMERIC CONVERSION
# =========================================================

df['interaction_score'] = pd.to_numeric(
    df['interaction_score'],
    errors='coerce'
)

df['base_price'] = pd.to_numeric(
    df['base_price'],
    errors='coerce'
)

df['customer_abv'] = pd.to_numeric(
    df['customer_abv'],
    errors='coerce'
)


# =========================================================
# CLEAN CATEGORY
# =========================================================

df['c_category'] = (
    df['c_category']
    .astype(str)
    .str.lower()
    .str.strip()
)


# =========================================================
# REMOVE INVALID VALUES
# =========================================================

df = df[
    (df['interaction_score'] > 0) &
    (df['base_price'] > 0) &
    (df['customer_abv'] > 0)
]

print("FINAL SHAPE:", df.shape)


# =========================================================
# SORT DATA
# =========================================================

df = df.sort_values(
    ['customer_no', 'order_date']
)


# =========================================================
# TRAIN TEST SPLIT
# =========================================================

test_df = df.groupby(
    'customer_no'
).tail(1)

train_df = df.drop(test_df.index)

print("\nTRAIN SHAPE:", train_df.shape)
print("TEST SHAPE:", test_df.shape)


# =========================================================
# RECENCY FEATURE
# =========================================================

max_date = train_df['order_date'].max()

train_df['days_since_purchase'] = (
    max_date - train_df['order_date']
).dt.days

train_df['recency_weight'] = np.exp(
    -train_df['days_since_purchase'] / 30
)


# =========================================================
# FINAL INTERACTION
# =========================================================

train_df['final_interaction'] = (

    train_df['interaction_score']
    *
    (1 + train_df['recency_weight'])
)


# =========================================================
# PRICE BUCKET
# =========================================================

train_df['price_bucket'] = pd.cut(
    train_df['base_price'],
    bins=[0,1000,1500,2000,3000,5000,100000],
    labels=[
        '0-1000',
        '1000-1500',
        '1500-2000',
        '2000-3000',
        '3000-5000',
        '5000+'
    ]
)


# =========================================================
# LABEL ENCODING
# =========================================================

user_encoder = LabelEncoder()
item_encoder = LabelEncoder()

train_df['user_id'] = user_encoder.fit_transform(
    train_df['customer_no']
)

train_df['item_id_encoded'] = item_encoder.fit_transform(
    train_df['product_id']
)


# =========================================================
# INTERACTION TABLE
# =========================================================

interaction_df = train_df.groupby(
    ['user_id', 'item_id_encoded'],
    as_index=False
)['final_interaction'].sum()


# =========================================================
# USER ITEM MATRIX
# =========================================================

n_users = interaction_df['user_id'].max() + 1

n_items = interaction_df['item_id_encoded'].max() + 1

user_item_matrix = coo_matrix(
    (
        interaction_df['final_interaction'],
        (
            interaction_df['user_id'],
            interaction_df['item_id_encoded']
        )
    ),
    shape=(n_users, n_items)
).tocsr()


# =========================================================
# ALS MODEL
# =========================================================

print("\nTRAINING ALS MODEL...")

als_model = AlternatingLeastSquares(
    factors=64,
    regularization=0.05,
    iterations=20,
    random_state=42
)

als_model.fit(user_item_matrix)

print("ALS MODEL TRAINED")


# =========================================================
# BPR MODEL
# =========================================================

print("\nTRAINING BPR MODEL...")

bpr_model = BayesianPersonalizedRanking(
    factors=64,
    learning_rate=0.01,
    regularization=0.01,
    iterations=30,
    random_state=42
)

bpr_model.fit(user_item_matrix)

print("BPR MODEL TRAINED")


# =========================================================
# PRODUCT LOOKUP
# =========================================================

product_lookup = train_df[[
    'item_id_encoded',
    'product_id',
    'product_name',
    'c_category',
    'base_price',
    'price_bucket',
    'tier'
]].drop_duplicates(
    subset=['item_id_encoded']
)


# =========================================================
# POPULARITY SCORE
# =========================================================

popularity_df = train_df.groupby(
    'product_id'
)['final_interaction'].sum().reset_index()

popularity_df.columns = [
    'product_id',
    'popularity_score'
]

popularity_df['popularity_score'] = (
    popularity_df['popularity_score']
    /
    popularity_df['popularity_score'].max()
)


# =========================================================
# HYBRID RECOMMENDATION FUNCTION
# =========================================================

def hybrid_recommendation(customer_no, top_n=3):

    if customer_no not in user_encoder.classes_:
        return None

    user_id = user_encoder.transform(
        [customer_no]
    )[0]

    user_items = user_item_matrix[user_id]

    customer_data = train_df[
        train_df['customer_no'] == customer_no
    ]

    if len(customer_data) == 0:
        return None

    customer_abv = customer_data[
        'customer_abv'
    ].mean()

    customer_bucket = customer_data[
        'price_bucket'
    ].mode()

    if len(customer_bucket) == 0:
        return None

    customer_bucket = customer_bucket[0]

    category_pref = (
        customer_data['c_category']
        .value_counts(normalize=True)
        .to_dict()
    )

    # ALS RECOMMENDATION

    als_ids, als_scores = als_model.recommend(
        userid=user_id,
        user_items=user_items,
        N=200,
        filter_already_liked_items=True
    )

    als_df = pd.DataFrame({
        'item_id_encoded': als_ids,
        'als_score': als_scores
    })

    # BPR RECOMMENDATION

    bpr_ids, bpr_scores = bpr_model.recommend(
        userid=user_id,
        user_items=user_items,
        N=200,
        filter_already_liked_items=True
    )

    bpr_df = pd.DataFrame({
        'item_id_encoded': bpr_ids,
        'bpr_score': bpr_scores
    })

    # MERGE ALS + BPR

    result = als_df.merge(
        bpr_df,
        on='item_id_encoded',
        how='outer'
    )

    result = result.fillna(0)

    # MERGE PRODUCT DETAILS

    result = result.merge(
        product_lookup,
        on='item_id_encoded',
        how='left'
    )

    # FILTER PRICE BUCKET

    result = result[
        result['price_bucket']
        == customer_bucket
    ]

    if len(result) == 0:
        return None

    # CATEGORY SCORE

    result['category_score'] = result[
        'c_category'
    ].map(category_pref).fillna(0)

    # PRICE SCORE

    result['price_score'] = 1 - (

        abs(
            result['base_price']
            - customer_abv
        )
        /
        customer_abv
    )

    result['price_score'] = result[
        'price_score'
    ].clip(lower=0)

    # POPULARITY SCORE

    result = result.merge(
        popularity_df,
        on='product_id',
        how='left'
    )

    result['popularity_score'] = result[
        'popularity_score'
    ].fillna(0)

    # NORMALIZATION

    score_columns = [
        'als_score',
        'bpr_score',
        'category_score',
        'price_score',
        'popularity_score'
    ]

    scaler = MinMaxScaler()

    result[score_columns] = scaler.fit_transform(
        result[score_columns]
    )

    # FINAL SCORE

    result['final_score'] = (

        result['als_score'] * 0.35 +

        result['bpr_score'] * 0.30 +

        result['category_score'] * 0.20 +

        result['price_score'] * 0.05 +

        result['popularity_score'] * 0.10
    )

    # REMOVE DUPLICATES

    result = result.drop_duplicates(
        subset=['product_id']
    )

    # TOP 3 PRODUCTS

    result = result.sort_values(
        by='final_score',
        ascending=False
    ).head(top_n)

    # FINAL OUTPUT

    result['customer_no'] = customer_no

    result = result[[
        'customer_no',
        'product_id',
        'product_name',
        'c_category',
        'tier',
        'price_bucket',
        'final_score'
    ]]

    return result


# =========================================================
# GENERATE RECOMMENDATIONS
# =========================================================

print("\nGENERATING RECOMMENDATIONS...")

recommendation_list = []

all_users = train_df['customer_no'].unique()

for cust in all_users:

    try:

        rec_df = hybrid_recommendation(
            cust,
            top_n=3
        )

        if rec_df is not None:
            recommendation_list.append(rec_df)

    except Exception as e:

        print("ERROR:", cust, e)


# =========================================================
# FINAL OUTPUT
# =========================================================

if len(recommendation_list) > 0:

    final_recommendations = pd.concat(
        recommendation_list,
        ignore_index=True
    )

    print("\nFINAL RECOMMENDATION SHAPE:")
    print(final_recommendations.shape)

    print("\nSAVING CSV...")

    final_recommendations.to_csv(
        "../output/final_all_output.csv",
        index=False
    )

    print("CSV SAVED SUCCESSFULLY")

else:

    print("NO RECOMMENDATIONS GENERATED")


# =========================================================
# SAVE MODELS
# =========================================================

print("\nSAVING MODELS...")

pickle.dump(
    als_model,
    open("../models/als_model.pkl", "wb")
)

pickle.dump(
    bpr_model,
    open("../models/bpr_model.pkl", "wb")
)

pickle.dump(
    user_encoder,
    open("../models/user_encoder.pkl", "wb")
)

pickle.dump(
    item_encoder,
    open("../models/item_encoder.pkl", "wb")
)

pickle.dump(
    product_lookup,
    open("../models/product_lookup.pkl", "wb")
)

pickle.dump(
    popularity_df,
    open("../models/popularity_df.pkl", "wb")
)

print("\nALL MODELS SAVED SUCCESSFULLY")