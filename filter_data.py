import pandas as pd

class FilterData:
    """""
    Read data from a CSV file into a dataframe.
    After reading, you can filter the data according to different criteria.
    """
    def __init__(self, file_path) -> None:
        """
        Read data from a CSV file into a dataframe.
        """
        self.df = pd.read_csv(file_path)

    def filter_condition_study(self, selected_condition, selected_group):
        """
        Filter data from a dataframe according to the given condition.
        """
        df_to_filter = self.df.copy()
        filtered_df = df_to_filter[df_to_filter["condition"] == selected_condition]
        filtered_df = filtered_df[filtered_df["group"] == selected_group]

        return filtered_df

    def filter_two_sessions(self, df_to_filter):
        """
        Filter data from a dataframe according to number of sessions.
        After filtering, the earlier sessions are tagged as 'before' and the later sessions are tagged as 'after'.
        """
        # Filtering the dataframe according to subjects with two sessions
        #filtered_df = df_to_filter.groupby('subject_code').filter(lambda x: x['session_id'].nunique() == 2 ).reset_index(drop=True)
        filtered_df = df_to_filter.copy()

        # Tag the min/max sessions
        max_session = filtered_df.groupby('subject_code')['session_id'].transform('max')
        min_session = filtered_df.groupby('subject_code')['session_id'].transform('min')

        # Create a new column for labeling
        filtered_df.loc[filtered_df['session_id'] == max_session, 'session_label'] = 'After'
        filtered_df.loc[filtered_df['session_id'] == min_session, 'session_label'] = 'Before'

        #filtered_df.loc[filtered_df['session_id'] == min_session.values, 'session_label'] = 'Before'
        #filtered_df.loc[filtered_df['session_id'] == max_session.values, 'session_label'] = 'After'
        
        return filtered_df

    def organize_data(self,df_to_organize):
        """
        Organise the data in the dataframe for statistical analysis.
        """
        first_columns = ['index','session_label','subject_code']
        new_columns = first_columns + [c for c in df_to_organize.columns if c not in first_columns]
        return df_to_organize[new_columns].copy()

    def run_filter_data(self, selected_condition, selected_group):
        """
        Run the filtering process.
        """
        filtered_df1 = self.filter_condition_study(selected_condition, selected_group)
        filtered_df2 = self.filter_two_sessions(filtered_df1)
        final_df = self.organize_data(filtered_df2)
        return final_df