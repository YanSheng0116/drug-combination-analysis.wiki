### This is because the only files downloaded from the zenodo package are x.npy and y.pkl, which are intermediates that have been processed and spliced together from certain raw tables. In order to reproduce it, I had to go back and analyze those original tables again.(https://github.com/qiaoliuhub/drug_combination/tree/master/data)

### 1. Drug–target binary matrix：Original drug × EntrezID binary target matrix. 
Path: chemicals/combine_drug_target_matrix.csv
### 2. RWR network propagation results: Random walk with restart (α=0.5) results (2401-dimensional, without mean centering). 
Path: chemicals/random_walk_simulated_result_matrix_2401_0.5_norm_36_whole_network_no_mean
### 3. PPI edge list: network/string_network. Three columns: EntrezID1, EntrezID2, weight (STRING confidence score). 
Path: network/string_network
### 4. PPI adjacency matrix: Same protein–protein interactions stored as a dense matrix. 
Path: network/string_network_matrix.csv
### 5. Gene list (2401 genes): List of the 2401 EntrezIDs used to align all feature matrices. 
Path: Genes/genes_2401_df.csv
### 6. Cell line × gene dependency matrix: Dependency scores for 35 cell lines × 2401 genes. 
Path: cl_gene_dp/new_gene_dependencies_35.csv
### 7. Cell line × gene expression matrix: Expression levels for 2401 genes × cell lines (normalized); may lack a file extension. 
Path: Gene_expression_raw/processed_expression_raw_norm
### 8. Synergy scores: Records of (drugA, drugB, cell_line, synergy_score). 
Path: synergy_score/synergy_score.csv
### 9. Intermediate features/labels:Pre-assembled model input X and labels y, ready to load directly. 
Path: synergy_score/X.npy & synergy_score/y.pkl


***

1. Read combine_drug_target_matrix.csv

2. Use string_network for RWR，comparing outcomes with random_walk_simulated_result_matrix_2401_0.5_…

3. Load dependency：new_gene_dependencies_35.csv

4. Load experession：processed_expression_raw_norm

5. Align genes：genes_2401_df.csv

6. Splice [drugA, drugB, cell_line]，labels from synergy_score.csv

7. Feed into Transformer to train