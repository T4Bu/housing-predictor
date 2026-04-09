# housing_predictor.py - predict house prices based on size using linear regression
#
# how it works:
# 1. loads housing data from a csv file (size in sqft and price)
# 2. shows basic stats and a scatter plot of the data
# 3. trains a linear regression model with scikit-learn
# 4. plots the regression line on top of the data
# 5. lets the user type in a house size and get a predicted price

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


def load_data(filename):
    # read the csv file into a dataframe
    try:
        df = pd.read_csv(filename)
        print(f"Loaded {len(df)} records from {filename}")
        return df
    except FileNotFoundError:
        print(f"Error: Could not find {filename}")
        return None
    except Exception as e:
        print(f"Error loading file: {e}")
        return None


def explore_data(df):
    # print out basic stats about the data
    print("\n--- Dataset Statistics ---")
    print(df.describe())
    print()

    # scatter plot of size vs price
    plt.figure(figsize=(8, 5))
    plt.scatter(df["Size (sqft)"], df["Price ($)"], color="blue", alpha=0.6)
    plt.xlabel("Size (sqft)")
    plt.ylabel("Price ($)")
    plt.title("House Size vs Price")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("scatter_plot.png")
    plt.show()
    print("Scatter plot saved to scatter_plot.png")


def train_model(df):
    # train a linear regression model on the data
    # X needs to be 2d array for sklearn so we use reshape
    X = df["Size (sqft)"].values.reshape(-1, 1)
    y = df["Price ($)"].values

    model = LinearRegression()
    model.fit(X, y)

    # print out the model details
    coef = model.coef_[0]
    intercept = model.intercept_
    predictions = model.predict(X)
    r2 = r2_score(y, predictions)

    print("\n--- Model Results ---")
    print(f"Coefficient (slope): {coef:.2f}")
    print(f"Intercept: {intercept:.2f}")
    print(f"R² Score: {r2:.4f}")
    print(f"\nThis means for every extra sqft, price goes up by about ${coef:.2f}")

    return model


def plot_regression(df, model):
    # plot the data points and the regression line together
    X = df["Size (sqft)"].values.reshape(-1, 1)
    y = df["Price ($)"].values
    predictions = model.predict(X)

    plt.figure(figsize=(8, 5))
    plt.scatter(X, y, color="blue", alpha=0.6, label="Actual data")
    plt.plot(X, predictions, color="red", linewidth=2, label="Regression line")
    plt.xlabel("Size (sqft)")
    plt.ylabel("Price ($)")
    plt.title("Linear Regression: House Size vs Price")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("regression_plot.png")
    plt.show()
    print("Regression plot saved to regression_plot.png")


def predict_price(model):
    # let the user enter a size and get a predicted price
    print("\n--- Price Predictor ---")
    print("Enter a house size in sqft to get a price estimate.")
    print("Type 'quit' to exit.\n")

    while True:
        user_input = input("House size (sqft): ").strip()

        if user_input.lower() in ("quit", "q", "exit"):
            print("Done predicting.")
            break

        try:
            size = float(user_input)
            if size <= 0:
                print("Size has to be a positive number.")
                continue

            predicted = model.predict([[size]])
            print(f"Estimated price for {size:.0f} sqft: ${predicted[0]:,.2f}\n")

        except ValueError:
            print("Thats not a valid number, try again.")


def main():
    print("=" * 45)
    print("  Housing Price Predictor")
    print("=" * 45)

    # load data
    df = load_data("housing_data.csv")
    if df is None:
        return

    # show stats and plot
    explore_data(df)

    # train the model
    model = train_model(df)

    # show regression line
    plot_regression(df, model)

    # let user make predictions
    predict_price(model)

    print("\nThanks for using the predictor!")


if __name__ == "__main__":
    main()
