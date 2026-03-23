import pandas as pd
import scipy.stats as stats
import statsmodels.stats.multitest as sm
import pingouin as pg
from statsmodels.stats.power import TTestPower as ttp

class TtestFiltered:
    """
    Perform a t-test to all areas from a chosen measurement, and you may remove the insignificant p-values.
    """
    def __init__(self, file_path):
        """
        Read data from a CSV file into a dataframe.
        """
        self.df = pd.read_csv(file_path)

    def perform_t_test(self, group, measurement):
        """
        Choose a measurement from the dataframe to perform t-test on.
        """
        # Separate the results to before and after.
        before_label = group[group['session_label'] == 'Before'][measurement]
        after_label = group[group['session_label'] == 'After'][measurement]

        # Perform the t-test
        df = pg.ttest(after_label, before_label, paired=True)

        return df

    def t_test_all_areas(self, measurement=None):
        """
        Perform the t-test on all areas.
        """
        results_df = self.df.groupby('index').apply(lambda x: self.perform_t_test(x, measurement), include_groups=False).reset_index()
        print(f'Number of sujects: {len(self.df["subject_code"].unique())}\n Measurement: {measurement}')    

        return results_df  

    def check_multiple_tests_all_areas(self,measurement):
        """
        Using FDR, do a multiple-testing for results
        """
        results_df = self.t_test_all_areas(measurement)
        reject, pvals_corrected , _, _= sm.multipletests(results_df['p-val'], alpha=0.05, method='fdr_bh')
        multipletests_corrected = pd.DataFrame({'reject':reject, 'pvals_corrected':pvals_corrected, 't_values': results_df["T"]})
        #if multipletests_corrected['reject'].all()=='False':
        #    print("No significant results after multiple testing correction (FDR).")
        #else:
        #   print(f'Significant results found after multiple testing correction (FDR).\n{multipletests_corrected[multipletests_corrected['reject']=='True']}')

        return multipletests_corrected

    def remove_insignificant_all_areas(self,measurement):
        """
        Remove the insignificant rows.
        """
        multipletests_corrected = self.check_multiple_tests_all_areas(measurement)
        without_insignificant = multipletests_corrected[multipletests_corrected['reject'] == 'True']

        return without_insignificant
    
    def single_test_power_analysis(self, effect_size, alpha=0.05, power=0.8):
        """
        Perform power analysis to calculate required sample size.
        """

        #this power analysis isn't for multiple tests. I need to check how to do power analysis for multiple tests
        analysis = ttp()
        sample_size = analysis.solve_power(effect_size=effect_size, alpha=alpha, power=power, alternative='two-sided')
        print(f'Required sample size for effect size {effect_size}, alpha {alpha}, power {power}: {sample_size}')

        return sample_size