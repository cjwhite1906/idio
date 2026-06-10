## This file is part of the materials for the ksingiak project.
## (c) Cameron White, 2020-2024

## ============================================================

from tools import read_file, insert_lines, write_file, add_connections

# Working directory
directory = '../model/graph'

# Function to add edges between UML blocks
def add_connections(files, edges):
    
    for f in files:
        print(f"\nProcessing file '{f}.dot'...")
        
        input_file_path = f'{directory}/{f}'  # Replace with your input file path
        output_file_path = input_file_path.replace('.dot','_final.dot')  # Replace with your desired output file path
        
        input_lines = read_file(input_file_path)
        
        # 1) Add specified connections
        modified_lines = add_connections(input_lines, edges)
        print("- Added specified connections.")
        
        # 2) Change attribute labels text color
        modified_lines_2 = [l.replace('fontcolor="green"','fontcolor="red"') for l in modified_lines]
        print("- Fixed attribute label font color.")
        
        
        modified_lines_final = modified_lines_2
        write_file(output_file_path, modified_lines_final)



# Composition edges not understood by `pyreverse`
ksingiak_model_edges = [ 
    ("Morpheme","Morphology","morphemes"),
    ("Phoneme","Phonology","phonemes"),
    ("Sign","Alphabet","letters")
]
logic_model_edges = [ 
    ("Morpheme","Morphology","morphemes"),
    ("Phoneme","Phonology","phonemes"),
    ("Sign","Alphabet","letters")
]



# ==== PIPELINE
add_connections(['classes_detail.dot', 'classes_overview.dot'] , ksingiak_model_edges)
print("\nPost-processing complete!")