# =========================================================
# IMPORT LIBRARIES
# =========================================================

import pickle
import pandas as pd


# =========================================================
# LOAD MODELS
# =========================================================

als_model = pickle.load(
    open("../models/als_model.pkl", "rb")
)

bpr_model = pickle.load(
    open("../models/bpr_model.pkl", "rb")
)

user_encoder = pickle.load(
    open("../models/user_encoder.pkl", "rb")
)

item_encoder = pickle.load(
    open("../models/item_encoder.pkl", "rb")
)

product_lookup = pickle.load(
    open("../models/product_lookup.pkl", "rb")
)

popularity_df = pickle.load(
    open("../models/popularity_df.pkl", "rb")
)

print("MODELS LOADED SUCCESSFULLY")


# =========================================================
# LOAD FINAL OUTPUT
# =========================================================

final_recommendations = pd.read_csv(
    "../output/final_all_output.csv"
)

print("RECOMMENDATION FILE LOADED")


# =========================================================
# CUSTOMER INPUT
# =========================================================

customer_no = input(
    "\nENTER CUSTOMER NUMBER: "
)


# =========================================================
# GET RECOMMENDATIONS
# =========================================================

result = final_recommendations[
    final_recommendations['customer_no'].astype(str)
    == str(customer_no)
]


# =========================================================
# OUTPUT
# =========================================================

if len(result) == 0:

    print("\nNO RECOMMENDATIONS FOUND")

else:

    print("\nTOP 3 RECOMMENDATIONS")

    print(
        result[[
            'customer_no',
            'product_id',
            'product_name',
            'c_category',
            'tier',
            'price_bucket',
            'final_score'
        ]]
    )