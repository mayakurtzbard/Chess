import pandas as pd
import scipy as sp
import numpy as np
import matplotlib.pyplot as plt
import statsmodels as sm
import pingouin as pg

class MixedAnovaControlExperiment:  
    def __init__(self, file_path_exp, file_path_control):
        """
        Read data from a CSV file into a dataframe.
        """
        self.df_exp = pd.read_csv(file_path_exp)
        self.df_control = pd.read_csv(file_path_control)
        df = pd.concat([self.df_exp, self.df_control], ignore_index=True)
        self.df = df

    def check_assumptions_ce(self, measurement):
        """
        Check the assumptions for mixed ANOVA.
        """
        # Check normality
        normality = pg.normality(self.df, dv=measurement, group='condition')
        print(f'Normality Test for {measurement} \n {normality}')
        
        # Check homogeneity of variances
        homogeneity = pg.homoscedasticity(self.df, dv=measurement, group='condition')
        print(f'Homogeneity of Variance Test for {measurement} \n {homogeneity}')
        
        # Check sphericity
        sphericity = pg.sphericity(self.df, dv=measurement, subject='subject_code', within='session_label')
        print(f'Sphericity Test for {measurement} \n {sphericity}')
        
        return normality, homogeneity, sphericity

    def mixed_anova_ce(self, measurement):
        """
        Perform mixed ANOVA on the given measurement.
        """
        anova_results = pg.mixed_anova(dv=measurement,
                                        within='session_label',
                                        between='condition',
                                        subject='subject_code',
                                        data=self.df)
        print(f'------- \n{measurement} \n------- \n {anova_results}')
        #add number of subjects
        return anova_results
    
    #def perform_mixed_anova_ce(self, measurement):
        """
        Perform the full mixed ANOVA analysis including assumption checks.
        """
        #first check assumptions if not compliant do not run anova if compliant run anova
        try:
            normality, homogeneity, sphericity = self.check_assumptions_ce(measurement)
            if (normality['normal'].all() and 
                homogeneity['equal_var'].all() and 
                sphericity['sphericity'].all()):
                anova_results = self.mixed_anova_ce(measurement)
                return anova_results
            else:
                print(f"Assumptions not met for {measurement}. ANOVA not performed.")
                return None
            
