from nilearn import plotting, surface, datasets
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
import warnings

class Visualisation:
    """
    Visualisation of t-values on an atlas.
    """

    def __init__(self, atlas_path, type="simple"):
        # Import the atlas
        self.atlas_img = nib.load(atlas_path)
        # Transform the data into a num array
        self.atlas_data = np.round(self.atlas_img.get_fdata())

    def df_to_stats_image(self, df_path, image_type, pval_df=None):
        # Import dataframe from a csv file
        self.df = pd.read_csv(df_path)
        # Create a new zeros map based on the atlas
        t_map = np.zeros_like(self.atlas_data)
        # Assign the t-value to the index (area)
        for index, row in self.df.iterrows():
            index_df = int(row['index'])
            t_value = row['T']
            # Match the index from the df to the index in the atlas
            t_map[self.atlas_data == index_df] = t_value
        # t_map = image.new_img_like(self.atlas_img, t_map)
        t_map = nib.Nifti1Image(t_map, self.atlas_img.affine)
        if image_type == "simple_stat_map":
            plotting.plot_stat_map(t_map,display_mode="mosaic")
        elif image_type == "surf_stat_map":
            
            pval_df = pd.read_csv(pval_df)
            pval_df = pval_df.set_index('index')
            
            def plot_stat_and_contours_safely(ax, hemi, view, draw_mesh, stat_map, surf_atlas, pval_df):
                plotting.plot_surf_stat_map(draw_mesh, stat_map, hemi=hemi, view=view, bg_map=None, 
                                            axes=ax, title=f'{hemi.capitalize()} Hemisphere, {view.capitalize()} View')
                
                levels = np.unique(surf_atlas)
                levels = levels[levels != 0]

                for level in levels:
                    
                    is_significant = False
                    level = int(level)

                    if level in pval_df.index:
                        p_val = pval_df.loc[level, 'pval']
                        if p_val < 0.05:
                            is_significant = True
                    if is_significant:
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                plotting.plot_surf_contours(surf_mesh=draw_mesh, roi_map=surf_atlas, axes=ax,
                                    levels=[level], colors=['black'], linewidths=3.0, alpha=1.0, zorder=100)
                        except ValueError:
                            pass

            fsaverage = datasets.fetch_surf_fsaverage()

            # Projwect the t-map
            surf_stat_left = surface.vol_to_surf(t_map, fsaverage.pial_left, radius=0, 
                                        n_samples=1, interpolation='linear')
            surf_stat_right = surface.vol_to_surf(t_map, fsaverage.pial_right, radius=0, 
                                        n_samples=1, interpolation='linear')
            
            # Project the atlas
            clean_atlas_img = nib.Nifti1Image(self.atlas_data, self.atlas_img.affine)
            surf_atlas_left = surface.vol_to_surf(clean_atlas_img, fsaverage.pial_left, radius=0, 
                                        n_samples=1, interpolation='nearest')
            surf_atlas_right = surface.vol_to_surf(clean_atlas_img, fsaverage.pial_right, radius=0, 
                                        n_samples=1, interpolation='nearest')
            
            # Figure's details
            fig, axes = plt.subplots(2, 2, figsize=(8, 6), subplot_kw={'projection': '3d'})
            #fig.patch.set_facecolor('black')
            #for ax in axes.flatten():
            #    ax.set_facecolor('black')
            clean_atlas_img = nib.Nifti1Image(self.atlas_data, self.atlas_img.affine)

            plot_configs = [(axes[0,0], 'left', 'lateral', fsaverage.infl_left, 
                            surf_stat_left, surf_atlas_left, pval_df),
                            (axes[1,0], 'left', 'medial', fsaverage.infl_left, 
                            surf_stat_left, surf_atlas_left, pval_df),
                            (axes[0,1], 'right', 'lateral', fsaverage.infl_right, 
                            surf_stat_right, surf_atlas_right, pval_df),
                            (axes[1,1], 'right', 'medial', fsaverage.infl_right, 
                            surf_stat_right, surf_atlas_right, pval_df)]
            
            for ax, hemi, view, draw_mesh, stat_map, surf_atlas, pval_df in plot_configs:
                plot_stat_and_contours_safely(ax, hemi, view, draw_mesh, stat_map, surf_atlas, pval_df)
        #plotting.plot_img_on_surf(t_map, views=["lateral", "medial"], hemispheres=["left", "right"], bg_on_data=True)
        plotting.show()