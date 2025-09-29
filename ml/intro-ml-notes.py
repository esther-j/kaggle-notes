import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = ""


csv_data = pd.read_csv(DATA_PATH)

# csv_data.features
features = [f"feature_to_train_{i}" for i in range(3)]

# create dataset and split into training and validation data
y = csv_data["target_feature"]
X = csv_data[features]
(train_X, train_y, val_X, val_y) = train_test_split(X, y)

# create decision tree model and fit on training data
test_model = DecisionTreeRegressor()
test_model.fit(train_X, train_y)

val_predictions = test_model.predict(val_X)
mae_nodes = mae_least = None
# get optimal number of nodes
for n_nodes in [50, 100, 200, 500]:
    cur_mae = mean_absolute_error(val_predictions, val_y)
    if mae_least == None or cur_mae < mae_least:
        mae_least = cur_mae
        mae_nodes = n_nodes

# create final model with optimal max_leaf_nodes
final_model = DecisionTreeRegressor(max_leaf_nodes=mae_nodes)
final_model.fit(train_X, train_y)
final_model.predict(val_X)
