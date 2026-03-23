from filter_data import FilterData as fd
import pandas as pd
from drafts.regression_age_sex import RegressionAgeSex as ras
from visualisation import Visualisation as vis
import os
                         
# making paths for the files to csv folders
#output_folder = "C:\\Users\\kurtz\\Python\\Chess\\csv_files"
#os.makedirs(output_folder, exist_ok=True)

# check filtering
#filtering = fd('C:\\Users\\kurtz\\Python\\Chess\\maya_chess_bjj.csv')
#final_df = filtering.run_filter_data("Learning", "Bjj")
#final_df.to_csv(f"{output_folder}\\bjj_filtered.csv", index=False, encoding="utf-8")

# check visualisation
atlas = 'C:\\Users\\kurtz\\Python\\Chess\\space-MNI152_atlas-schaefer2018tian2020_res-1mm_den-400_div-7networks_dseg.nii'
check_vis = 'C:\\Users\\kurtz\\Python\\Chess\\csv_files\\bjj_lmm_results_zfmean_tval.csv'
visual = vis(atlas)
vis.df_to_stats_image(visual,check_vis, "surf_stat_map", 'C:\\Users\\kurtz\\Python\\Chess\\csv_files\\bjj_lmm_results_zfmean_pval.csv')

# check regression
#rasing = ras("C:\\Users\\kurtz\\Python\\Chess\\chess_filtered.csv")
#checkdf = rasing.processed_df("zfmean","difference")
#print(checkdf)
#checkdf.to_csv("relative_change_madmedian.csv", index=False, encoding="utf-8")
#checkdf = rasing.whole_brain_linear_regression("zfmean","relative_change")

# check mixed anova
#from mixed_anova_control_experiment import MixedAnovaControlExperiment as mance
#anova_check = mance("C:\\Users\\kurtz\\Python\\Chess\\chess_filtered.csv",
#                        "C:\\Users\\kurtz\\Python\\Chess\\chess_filtered_control.csv")
#anova_results = anova_check.mixed_anova_ce("qfmean")

#df = pd.read_parquet("C:\\Users\\kurtz\\Python\\Chess\\maya_chess_bjj.parquet", engine='pyarrow')
#df.to_csv("C:\\Users\\kurtz\\Python\\Chess\\maya_chess_bjj.csv", index=False, encoding="utf-8")