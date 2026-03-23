import pandas as pd
import scipy.stats as stats
import pingouin as pg
from statsmodels.stats import multitest as smmt
from statsmodels.stats.power import TTestPower as ttp
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt


class StatisticsChess:
    """
    This class contains different statistical components for analyzing data of the gray matter volume from MRI-DTI (i.e. DTI) scans.
    These scans are from subjects who attended a 6-week chess course, before and after the course.
    Here, we will use these methods on the mean diffusivity of the gray matter.

    The next classes that inherit from this class are testing:
    1. Paired T-Test
    2. Multiple Linear Regression
    3. Behavioral and Structural Correlation
    4. Mixed ANOVA            ***** For me to notice - I have only one subject in the control group *****
    5. Power Analysis
    """
    def __init__(self, file_path):
        """
        Read data from a CSV file into a dataframe.
        """
        self.df = pd.read_csv(file_path)
        # Change the string values of sex to numerical values - Female (F) : 0, Male (M) : 1
        self.df['sex'] = self.df['sex'].map({'M':1, 'F':0})

        # Add a messurement check here to see if the measurement exists in the dataframe.
        # Consider displaying relevant info, such as sample size, messurement used, number of males and females, age range, etc.
        # Maybe calculate the mean time between scans using the session_id.

    def diff_or_rel_change_df(self, measurement, parameter):
        """
        Create a new dataframe with the difference or the relative change (i.e. parameter) between the sessions.
        Decide which messurement to put into the dataframe. 
        Each row is an area of the brain of each subject.
        """
        # Filter the dataframe so it'll have only the relevant columns - info about subject and the area, and the measurement
        df_processed = self.df[["index",
                                "session_label",
                                "subject_code",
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
            df_pivot[f'difference'] = df_pivot['After'] - df_pivot['Before']
        elif parameter == "relative_change":
            df_pivot[f'relative_change'] = (df_pivot['After'] - df_pivot['Before']) / df_pivot['Before']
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

class TTest(StatisticsChess):
    """
    This class performs a t-test to all areas from a chosen measurement, can remove the insignificant p-values and can predict a sample size for future research, using power analysis.
    Here, we are using Binyamini-Hochberg FDR for multiple testing correction.
    """
    def __init__(self, file_path):
        super().__init__(file_path)

    def perform_t_test(self, group, measurement):
        """
        Choose a measurement from the dataframe to perform t-test.
        """
        # Separate the results to before and after.
        before_label = group[group['session_label'] == 'Before'][measurement]
        after_label = group[group['session_label'] == 'After'][measurement]

        # Perform the t-test
        df = pg.ttest(after_label, before_label, paired=True)

        return df

    def t_test_all_rois(self, measurement=None):
        """
        Perform the t-test on all regions of interest (i.e. ROIs).
        """
        results_df = self.df.groupby('index').apply(
            lambda x: self.perform_t_test(x, measurement), include_groups=False
            ).reset_index()
        print(f'Number of sujects: {len(self.df["subject_code"].unique())}\n Measurement: {measurement}')    

        return results_df  

    def check_multiple_tests_all_rois(self,measurement, alpha=0.05):
        """
        Using Binyamini-Hochberg FDR, do a multiple-testing for results.
        Default alpha is 0.05.
        """
        # Perform t-test for all ROIs
        results_df = self.t_test_all_rois(measurement)

        # Do a multiple testing correction, using BH-FDR
        reject, pvals_corrected , _, _= smmt.multipletests(results_df['p-val'], alpha, method='fdr_bh')

        # Create a new dataframe to store the results
        multipletests_corrected = pd.DataFrame({'ROI': results_df['index'], 'reject':reject, 'pvals_corrected':pvals_corrected, 't_values': results_df["T"]})

        # Display significant results
        if multipletests_corrected['reject'].all()=='False':
            print("No significant results after multiple testing correction (FDR).")
        else:
            print(f'Significant results found after multiple testing correction (FDR):\n{multipletests_corrected[multipletests_corrected['reject']=='True']}')

        return multipletests_corrected

    def remove_insignificant_all_rois(self,measurement):
        """
        Remove the insignificant rows.
        """
        multipletests_corrected = self.check_multiple_tests_all_rois(measurement)
        without_insignificant = multipletests_corrected[multipletests_corrected['reject'] == 'True']

        return without_insignificant

class Regression(StatisticsChess):
    """
    This class creates a multiple regression model according to age and sex.
    First, it create a new dataframe with the difference or the relative change between the two scans.
    Using this dataframe, it create a multiple regression model for predicting the changes in the mean diffusivity for the whole brain.
    """
    def __init__(self, file_path):
        super().__init__(file_path)

    def whole_brain_linear_regression(self, measurement, parameter):
        """
        Create a multiple linear regression model for the requested MD measurement and parameter.
        This regression model is for the whole brain.
        """
        df = self.diff_or_rel_change_df(measurement, parameter)
        demographics = df.groupby('subject_code').agg({
            'age_at_scan': 'mean',
            'sex': 'first',
            }).reset_index()
        # Calculate the mean of the measurement for each subject (mean across all areas)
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
        print(f"{measurement}'s {parameter}'s results summary:\n{results.summary()}")

        # Prepare data for visualisation
        prediction = results.predict(X)
        df_regression['prediction'] = prediction

        # Create plots to visualise the model. Plot each sex separately when x2=0 it's female and when x2=1 it's male
        # female - X2=0
        #predictions
        plt.plot(df_regression["age_at_scan"][df_regression["sex"]==0], 
                    df_regression["prediction"][df_regression["sex"]==0], 
                    '-', color = 'blue', label = 'Female')
        #raw data
        plt.scatter(df_regression["age_at_scan"][df_regression["sex"]==0], 
                    df_regression[parameter][df_regression["sex"]==0], 
                    marker = 'o', color = 'blue')

        # male - X2=1
        #predictions
        plt.plot(df_regression["age_at_scan"][df_regression["sex"]==1], 
                df_regression["prediction"][df_regression["sex"]==1], 
                '-', color = 'red', label = 'Male')
        #raw data
        plt.scatter(df_regression["age_at_scan"][df_regression["sex"]==1], 
                    df_regression[parameter][df_regression["sex"]==1], 
                    marker = 'o', color = 'red')

        # Add labels
        plt.xlabel('Age at Scan')
        plt.ylabel(''+parameter)
        plt.title(f'Multiple Linear Regression according to Age and Sex - {parameter}')
        plt.legend()
        plt.tight_layout()
        plt.show()

        return results

class StructuralBehavioralCorrelation(StatisticsChess):
    """
    This class performs a corrleation analysis between the volume changes in the brain and behavioral data (scores from the chess course).
    We can choose to do this analysis for specific areas or for the whole brain.
    """
    def __init__(self, file_path, behavioral_data_file):
        """
        Read data from behavioral CSV file into dataframes. 
        """
        self.structural_df = super().__init__(file_path)
        self.behavioral_df = pd.read_csv(behavioral_data_file)

    def process_behavioral_data(self):
        """
        Process the behavioral data to get the differences in scores before and after the chess course.
        """
        self.behavioral_df['score_difference'] = self.behavioral_df['After'] - self.behavioral_df['Before']
        return self.behavioral_df[['subject_code', 'score_difference']]
    
    def correlate_whole_brain_structure_behavior(self, measurement, parameter):
        """
        Perform correlation analysis between structural changes and behavioral changes.
        """
        structural_diffs_df = self.diff_or_rel_change_df(measurement, parameter='difference')
        behavioral_diffs_df = self.process_behavioral_data()

        # Calculate the mean of the measurement for each subject (mean across all areas)
        mean_structural_diffs_df = structural_diffs_df.groupby('subject_code').agg({
            parameter: 'mean',
            }).reset_index()

        # Merge structural and behavioral data on subject_code
        merged_df = mean_structural_diffs_df.merge(behavioral_diffs_df, on ='subject_code', how = 'outer')

        # Perform correlation analysis
        correlation_results = merged_df.groupby('subject_code').apply(
            lambda x: stats.pearsonr(x[parameter], x['score_difference'])
        ).reset_index()

        print(f'Correlation results between the structural differences and behavioral score differences:\n{correlation_results}')

        # Create a plot to visualise the correlation:
        fig = plt.figure(1)
        # Scartter plot for raw data
        plt.scatter(merged_df[parameter], merged_df['score_difference'], marker = 'o', color = 'blue')
        # Linear correlation plot
        res = stats.linregress(merged_df['score_difference'], merged_df[parameter])
        plt.plot(merged_df['score_difference'], res.intercept + res.slope*merged_df['score_difference'], marker = '-', color ='red')
        plt.title(f'Correlation between Structural changes and Behavioral Score Differences ({measurement})')
        plt.ylabel(f'MD changes ({measurement})')
        plt.xlabel('Behavioral score differences')
        plt.annotate(f'r = {res.rvalue:.2f}', xy=(0.7, 0.9))
        plt.tight_layout()
        plt.show()

        return correlation_results

class MixedANOVAAndLMM(StatisticsChess):
    def __init__(self, file_path_exp, file_path_control):
        """
        Read data from a CSV file into a dataframe.
        """
        super().__init__(file_path_exp)
        self.df_exp = self.df
        print(self.df_exp)
        self.df_control = pd.read_csv(file_path_control)
        print(self.df_control)
        df = pd.concat([self.df_exp, self.df_control], ignore_index=True)
        print(df)
        df['group_combined'] = df['group'] + '_' + df['condition']
        self.df = df

    def check_assumptions(self, measurement, data=None):
        """
        Check the assumptions for mixed ANOVA.
        """
        # Check normality
        print(self.df['group_combined'].unique())
        normality = pg.normality(self.df, dv=measurement, group='group_combined')
        #print(f'Normality Test for {measurement} \n {normality}')
        
        # Check homogeneity of variances
        homogeneity = pg.homoscedasticity(self.df, dv=measurement, group='group_combined')
        #print(f'Homogeneity of Variance Test for {measurement} \n {homogeneity}')
        
        # Check sphericity
        sphericity = pg.sphericity(self.df, dv=measurement, subject='subject_code', within='session_label', )
        #print(f'Sphericity Test for {measurement} \n {sphericity}')
        
        return normality, homogeneity, sphericity

    def mixed_anova(self, measurement, data=None):
        """
        Mixed ANOVA on the given measurement.
        """
        anova_results = pg.mixed_anova(dv=measurement,
                                        within='session_label',
                                        between='group_combined',
                                        subject='subject_code',
                                        data=self.df)
        print(f'------- \n{measurement} \n------- \n{anova_results}\n\nNumber of experimental subjects: {len(self.df_exp["subject_code"].unique())} \nNumber of control subjects: {len(self.df_control["subject_code"].unique())}')
        
        return anova_results
    
    def perform_mixed_anova(self, measurement):
        """
        Perform the full mixed ANOVA analysis including assumption checks.
        """
        # First check assumptions. If not compliant - do not run anova. If compliant - run anova.
        def process_single_test(roi):
            n, h, s = self.check_assumptions(measurement, data=roi)

            #pull the results of assumps check
            is_normal = n['normal'].all()
            is_homogeneous = h['equal_var'].all()
            is_spheric = s[0]

            if is_normal and is_homogeneous and is_spheric:
                return self.mixed_anova(measurement, data=roi)
            
            return None
        
        anova_results = self.df.groupby('index').apply(lambda x: process_single_test(x), include_groups=False)
        print(f'ANOVA results for {measurement}:\n{anova_results}')
        if not anova_results.empty:
            final_results = anova_results.dropna().reset_index()
            return final_results
    
            return None

        #anova_results = self.df.groupby('index').apply(
         #   lambda x: (
          #      self.mixed_anova(x, measurement), include_groups=False
           #     if: (
            #        self.check_assumptions(measurement, data=x)[0]['normal'].all() and
             #       self.check_assumptions(measurement, data=x)[1]['equal_var'].all() and
              #      self.check_assumptions(measurement, data=x)[2][0] # sphericity
               # )
                #else:
                 #   None
         #   ), include_groups=False
        #).reset_index()

        #if not anova_results.empty:
         #   return anova_results.dropna().reset_index()

        #print(f"Assumptions not met for {measurement}. ANOVA not performed.")

                    #assumps_check['normal'].any() and 
                    #assumps_check['equal_var'].any() and 
                    #assumps_check['sphericity'].any()):
                    #anova_results = self.df.groupby('index').apply(
                #lambda x: self.mixed_anova(x, measurement), include_groups=False
                #).reset_index()
            
            #return anova_results
        #else:
            #print(f"Assumptions not met for {measurement}. ANOVA not performed.")
            #return None
        
    #def mixed_anova_figure(self):

    def linear_mixed_model(self, measurement, reference_group, test_group, stat_value='p-val', which_slope='interaction', do_fdr=True):
        
        roi_results = []
        # Get the unique ROIs
        all_rois = self.df['index'].unique()
        # Formula for LMM
        lm_formula = f"{measurement} ~ C(session_label, Treatment('Before')) * C(group_combined, Treatment('{reference_group}'))"

        #Loop through each ROI for the LMM analysis
        for roi in all_rois:
            # Subset the data for the current ROI
            roi_data = self.df[self.df['index'] == roi]
            # Create the model
            lmm_model = smf.mixedlm(lm_formula, data = roi_data, groups = roi_data['subject_code']).fit()
            if stat_value == 'p-val':
                if which_slope == 'interaction':
                    # Get the p-value for the interaction between session and group
                    interaction_pval = lmm_model.pvalues[f"C(session_label, Treatment('Before'))[T.After]:C(group_combined, Treatment('{reference_group}'))[T.{test_group}]"]
                    # Save in a list
                    roi_results.append({"index": roi, 
                                    "Uncorrected_Interaction_pval": interaction_pval, 
                                    "Coefficients": lmm_model.params[f"C(session_label, Treatment('Before'))[T.After]:C(group_combined, Treatment('{reference_group}'))[T.{test_group}]"]})
                elif which_slope == 'session_label':
                    # Get the p-value for the session_label
                    session_label_pval = lmm_model.pvalues["C(session_label, Treatment('Before'))[T.After]"]
                    # Save in a list
                    roi_results.append({"index": roi, 
                                    "Uncorrected_Session_Label_pval": session_label_pval, 
                                    "Coefficients": lmm_model.params["C(session_label, Treatment('Before'))[T.After]"]})
            elif stat_value == 't-val':
                if which_slope == 'interaction':
                    # Get the t-value for the interaction between session and group
                    interaction_tval = lmm_model.tvalues[f"C(session_label, Treatment('Before'))[T.After]:C(group_combined, Treatment('{reference_group}'))[T.{test_group}]"]
                    # Save in a list
                    roi_results.append({"index": roi, 
                                    "T": interaction_tval, 
                                    "Coefficients": lmm_model.params[f"C(session_label, Treatment('Before'))[T.After]:C(group_combined, Treatment('{reference_group}'))[T.{test_group}]"]})
                elif which_slope == 'session_label':
                    # Get the t-value for the session_label
                    session_label_tval = lmm_model.tvalues["C(session_label, Treatment('Before'))[T.After]"]
                    # Save in a list
                    roi_results.append({"index": roi, 
                                    "T": session_label_tval, 
                                    "Coefficients": lmm_model.params["C(session_label, Treatment('Before'))[T.After]"]})
        # Create a dataframe for the results
        lmm_results_df = pd.DataFrame(roi_results)

        if do_fdr==True:
            # Do FDR correction for the p-values
            reject, pvals_corrected , _, _= smmt.multipletests(lmm_results_df['Uncorrected_Interaction_pval'], alpha=0.1, method='fdr_bh')
            # Add the corrected p-values and the decision to the dataframe
            lmm_results_df['Corrected_Interaction_pval'] = pvals_corrected
            lmm_results_df['Significant'] = reject
            # Show only the significant results
            lmm_results_df = lmm_results_df[lmm_results_df['Significant'] == True].reset_index(drop=True)
            print(f'LMM results for {measurement}:\n{lmm_results_df}')
            uncorrected_significant = lmm_results_df[lmm_results_df['Uncorrected_Interaction_pval'] < 0.05]
            print(f'LMM results for {measurement} with uncorrected p-value < 0.05:\n{uncorrected_significant}')
        else:
            print(f'LMM results for {measurement}:\n{lmm_results_df}')
            return lmm_results_df

        return lmm_results_df



    ###### Continue this class #######

class PowerAnalysis(StatisticsChess):
    """
    This class performs a power analysis to predict the required sample size for future studies.
    """
    def __init__(self, file_path):
        super().__init__(file_path)
    
    def single_test_power_analysis(self, effect_size, alpha=0.05, power=0.8):
        """
        Perform power analysis for a single test to calculate required sample size.
        """
        analysis = ttp()
        sample_size = analysis.solve_power(effect_size=effect_size, alpha=alpha, power=power, alternative='two-sided')
        print(f'Required sample size for effect size {effect_size}, alpha {alpha}, power {power}: {sample_size}')

        return sample_size
    
    ###### Continue this class #######