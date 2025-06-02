| No. | Data Name                         | Description                                                                                      | File Path                                                                                     |
|-----|----------------------------------|--------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------|
| 1   | Drug-target binary matrix        | Binary matrix of drugs × Entrez gene IDs representing drug-target interactions                   | `chemicals/combine_drug_target_matrix.csv`                                                   |
| 2   | RWR feature matrix               | Random Walk with Restart (RWR, α=0.5) result; 2401 features per drug, not mean-centered          | `chemicals/random_walk_simulated_result_matrix_2401_0.5_norm_36_whole_network_no_mean`      |
| 3   | PPI edge list                    | STRING protein-protein interaction (PPI) edges: EntrezID1, EntrezID2, and confidence score       | `network/string_network`                                                                     |
| 4   | PPI adjacency matrix             | Dense adjacency matrix of STRING PPI network                                                     | `network/string_network_matrix.csv`                                                          |
| 5   | Gene list (2401 genes)           | List of 2401 Entrez gene IDs used across all matrices                                            | `Genes/genes_2401_df.csv`                                                                    |
| 6   | Cell line × gene dependency      | Gene dependency scores for 35 cell lines × 2401 genes                                            | `cl_gene_dp/new_gene_dependencies_35.csv`                                                    |
| 7   | Cell line × gene expression      | Gene expression matrix (2401 genes × cell lines); normalized expression levels                   | `Gene_expression_raw/processed_expression_raw_norm`                                          |
| 8   | Synergy scores                   | DrugA, DrugB, cell_line, and corresponding synergy score                                         | `synergy_score/synergy_score.csv`                                                            |
| 9   | Final input features and labels | Pre-processed model inputs (X) and labels (y) for training                                       | `synergy_score/X.npy` and `synergy_score/y.pkl`                                              |


🔁 Data Processing Workflow (Simplified)

1. Load the drug-target matrix from `combine_drug_target_matrix.csv`.

2. Use STRING network in string_network to perform RWR and extract feature matrix.

3. Align gene features using `genes_2401_df.csv`.

4. Load gene dependency data (`new_gene_dependencies_35.csv`).

5. Load gene expression matrix (`processed_expression_raw_norm`).

6. Merge all features and link to synergy labels from `synergy_score.csv`.


