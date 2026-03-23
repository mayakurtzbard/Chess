import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

class RegressionAgeSex:
    """
    Create a multiple regression model according to age and sex.
    """
    def __init__(self,file_path):
        """
        Read data from a CSV file into a dataframe. Usually the data is sorted into before and after
        """
        self.df = pd.read_csv(file_path)
        self.df['sex'] = self.df['sex'].map({'M':1, 'F':0})
    
    def processed_df(self, measurement, parameter):
        """
        Create a new dataframe with the difference or the relative change between the sessions.
        Decide which messurement to put into the dataframe. 
        Each row is an area of the brain of each subject.
        """
        # Filter the dataframe so it'll have only the relevant columns - info about subject and the area, and the measurement
        df_processed = self.df[["index",
                                "session_label",
                                "subject_code",
                                "Unnamed: 0",
                                "name",
                                "base_name",
                                "Label Name",
                                "network",
                                "component",
                                "hemisphere",
                                measurement,
                                "session_id",
                                "age_at_scan",
                                "sex",
                                "study",
                                "group",
                                "condition"]].copy()
        
        # Using pivot to create a dataframe with each subject and ROI ('Index' column) as a row, and the session label as columns
        df_pivot = df_processed.pivot(index=["subject_code", "index"],
                                                columns="session_label",
                                                values = measurement).reset_index()
        # Create a new column for the difference or the relative change
        if parameter == "difference":
            df_pivot['difference'] = df_pivot['After'] - df_pivot['Before']
        elif parameter == "relative_change":
            df_pivot['relative_change'] = (df_pivot['After'] - df_pivot['Before']) / df_pivot['Before']
        # Save subject info into a dataframe to merge later
        subject_info = df_processed.groupby("subject_code").agg({
                                    "age_at_scan":"mean",
                                    "sex":"first",
                                    "study":"first",
                                    "group":"first",
                                    "condition":"first"
                                    }).reset_index()
        # Save ROI info into a dataframe to merge later
        roi_info = df_processed[["index",
                                "name",
                                "base_name",
                                "Label Name",
                                "network",
                                "component",
                                "hemisphere",]].drop_duplicates()
        # Merge everything back together to a dataframe
        new_df = (df_pivot
                    .merge(roi_info, on="index", how="left")
                    .merge(subject_info, on="subject_code", how="left"))

        return new_df

    def whole_brain_linear_regression(self, measurement, parameter):
        """
        Create a linear regression model for the requested dataframe.
        This regression model is for the whole brain, not for each ROI/ network separately.
        """
        df = self.processed_df(measurement, parameter)
        demographics = df.groupby('subject_code').agg({
            'age_at_scan': 'mean',
            'sex': 'first',
            }).reset_index()
        # Calculate the mean of the measurement for each subject
        mean_df = df.groupby('subject_code').agg({
            parameter: 'mean',
            }).reset_index()
        # Build the model according to age and sex
        X = demographics[["age_at_scan", "sex"]]
        Z = mean_df[parameter]
        df_regression = pd.concat([X, Z], axis=1).dropna()
        X = df_regression[["age_at_scan", "sex"]]
        Z = df_regression[parameter]
        # Add a constant term to the predictor
        X = sm.add_constant(X)
        # Create and fit the regression model
        model = sm.OLS(Z, X)
        results = model.fit()
        print(f"{measurement}'s results summary:\n{results.summary()}")

        # Prepare data for visualisation
        prediction = results.predict(X)
        df_regression['prediction'] = prediction
        #df_regression.sort_values(by=['prediction'], inplace=True)
        male_count = df_regression["sex"].value_counts()[1]
        female_count = df_regression["sex"].value_counts()[0]

        # Prepare the parameter of the model to visualise
        coef = results.params
        #residuals = results.resid
        #print(f"coef:\n{coef}\nresiduals:\n{residuals}")

        # Create plots to visualise the model
        fig = plt.figure(1)
        # I should plot each sex separately when x2=0 it's female and when x2=1 it's male
        # female - X2=0
        #predictions
        plt.plot(df_regression["age_at_scan"][df_regression["sex"]==0], 
                    df_regression["prediction"][df_regression["sex"]==0], 
                    '-', color='blue', label='Female')
        #raw data
        plt.scatter(df_regression["age_at_scan"][df_regression["sex"]==0], 
                    df_regression[parameter][df_regression["sex"]==0], 
                    marker='o', color='blue')

        # male - X2=1
        #predictions
        plt.plot(df_regression["age_at_scan"][df_regression["sex"]==1], 
                df_regression["prediction"][df_regression["sex"]==1], 
                '-', color='red', label='Male')
        #raw data
        plt.scatter(df_regression["age_at_scan"][df_regression["sex"]==1], 
                    df_regression[parameter][df_regression["sex"]==1], 
                    marker='o', color='red')
        plt.xlabel('Age at Scan')
        plt.ylabel(''+parameter)
        plt.title(f'Multiple Linear Regression according to Age and Sex - {measurement}')
        plt.legend()

        #fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
        # Plot the model according to age
        #plot_age.scatter(df_regression[["age_at_scan"]], Y, label='Data points')
        #plot_age.plot(df_regression[["age_at_scan"]], df_regression["prediction"] , color='red', label='Regression line')
        #plot_age = sm.graphics.plot_partregress(endog=Y,
        #                                    exog_i=df_regression["age_at_scan"],
        #                                    exog_others=df_regression["sex"],
        #                                    data=df_regression,
        #                                    obs_labels=False,
        #                                    ax=ax1)
        #plt.xlabel('Age at Scan')
        #plt.ylabel(''+parameter)
        #plt.title('Partial Linear Regression according to Age')
        # Plot the model according to sex


        #plot_sex = fig.add_subplot(1, 2, 2)
        #mean_prediction_sex = df_regression.groupby('sex')['prediction'].mean().reset_index()
        #mean_prediction_sex['sex'] = mean_prediction_sex['sex'].map({0:'Female', 1:'Male'})
        #print(mean_prediction_sex)
        #plot_sex.scatter(df_regression[["sex"]], Y, label='Data points')
        #plot_sex.bar(mean_prediction_sex["sex"], mean_prediction_sex["prediction"])
        #plot_sex = smf.graphics.plot_partregress(endog=Y,
        #                                    exog_i=df_regression["sex"],
        #                                    exog_others=df_regression["age_at_scan"],
        #                                    data=df_regression)

        #plot_sex.annotate(f'Males: {male_count} \nFemales: {female_count} \nR-squared: {model.rsquared:.3f} \n {measurement}',
        #                   xy=(0.7, 0.9), xycoords='axes fraction')
        #plt.xlabel('Sex')
        #plt.ylabel(''+parameter)
        #plt.title('Linear Regression according to Sex')

        plt.tight_layout()
        plt.show()

        return results 
# Create a multiple regression model for network 
# Maybe I should t-test according to network, but still I don't have a lot of subjects        

        


# 1. look at the results from after-before and after-before/before - that's the dependent variable y
# 2. do a multiple regression for sex(beta1) & age (beta2)
# 3. check to see if without the sex & age, the regression starts at zero

# 1.a. create a dataframe in which the results are after-before

# 1.b. create a dataframe in which the results are after-before/before

# 2.a. create a multiple regression model - sex&age
## check to see how to numerise sex - answer: F=0, M=1
## read more about multiple regression model for the third section above