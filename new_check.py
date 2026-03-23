from statistics_chess import StatisticsChess as sc
from statistics_chess import TTest as ttest
from statistics_chess import Regression as reg
from statistics_chess import MixedANOVAAndLMM as manova
from statistics_chess import StructuralBehavioralCorrelation as sbc
from visualisation import Visualisation as vis
import pandas as pd
import os

# making paths for the files to csv folders
output_folder = "C:\\Users\\kurtz\\Python\\Chess\\csv_files"
os.makedirs(output_folder, exist_ok=True)

# check ttest
#testing_t = ttest('C:\\Users\\kurtz\\Python\\Chess\\fixed_bjj_learning_filtered.csv')
#final_t_testing = testing_t.t_test_all_rois("zfmean")
#final_t_testing = final_t_testing[final_t_testing['p-val'] < 0.05]
#final_t_testing = testing_t.check_multiple_tests_all_rois("zfmean")
#final_t_testing = testing_t.remove_insignificant_all_rois("madmedian")
#print(final_t_testing)
#final_t_testing.to_csv(f"{output_folder}\\t_test_chess_zfmean.csv", index=False)

# check regression
#reging = reg("C:\\Users\\kurtz\\Python\\Chess\\chess_learning_filtered.csv")
#checkdf = reging.whole_brain_linear_regression("zfmean","difference")

# check mixed anova
testiing_anova = manova("C:\\Users\\kurtz\\Python\\Chess\\csv_files\\chess_learning_filtered.csv", "C:\\Users\\kurtz\\Python\\Chess\\csv_files\\bjj_learning_lmm_filtered.csv")
#assumps = testiing_anova.check_assumptions("qfmean")
#anova_results = testiing_anova.perform_mixed_anova("qfmean")
lmm_results = testiing_anova.linear_mixed_model("zfmean", "Bjj_Learning", "Chess_Learning", 'p-val', 'interaction', False)
lmm_results.to_csv(f"{output_folder}\\interaction_lmm_results_zfmean_pval.csv", index=False)