from operator import index
#from filter_data import FilterData as fd
from drafts.ttest_filtered import TtestFiltered as tf
import pandas as pd

testing = tf('C:\\Users\\kurtz\\Python\\Chess\\chess_filtered_new.csv')
final_t_testing = testing.t_test_all_areas("qfmean")
final_t_testing = final_t_testing[final_t_testing['p-val'] < 0.05]
#final_t_testing = testing.check_multiple_tests_all_areas("madmedian")
#final_t_testing = testing.t_test_networks("madmedian")
#final_t_testing = testing.check_multiple_tests_networks("madmedian")
#final_t_testing = final_t_testing[final_t_testing['p_value'] < 0.7]
#final_t_testing = testing.remove_insignificant_all_areas("madmedian")
print(final_t_testing)
#final_t_testing.to_csv("check_visualisation_qfmean_chess_new.csv", index=False)

#filtering = fd()