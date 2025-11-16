import pandas as pd

# Read both Excel files
df1 = pd.read_excel('illness_text_dataset.xlsx', sheet_name=0)  # Sheet 1 of File 1
df2 = pd.read_excel('dataset.xlsx', sheet_name=0)  # Sheet 1 of File 2

# Merge by appending rows
merged_df = pd.concat([df1, df2], ignore_index=True)

# Save merged data to a new Excel file
merged_df.to_excel('merged_output.xlsx', index=False)