from utils import read_file, insert_lines, write_file, add_connections


## ==== SPECIFY INPUTS
directory = '../model/graph'
files = ['classes_detail', 'classes_overview'] # Files to be processed
spec_cls_edges = [ # composition edges not understood by `pyreverse`
    ("Morpheme","Morphology","morphemes"),
    ("Phoneme","Phonology","phonemes"),
    ("Sign","Alphabet","letters")
]

## ==== POST-PROCESSING PIPELINE
for f in files:
    print(f"\nProcessing file '{f}.dot'...")
    
    input_file_path = f'{directory}/{f}.dot'  # Replace with your input file path
    output_file_path = f'{directory}/{f}_final.dot'  # Replace with your desired output file path
    
    input_lines = read_file(input_file_path)
    
    # 1) Add specified connections
    modified_lines = add_connections(input_lines, spec_cls_edges)
    print("- Added specified connections.")
    
    # 2) Change attribute labels text color
    modified_lines_2 = [l.replace('fontcolor="green"','fontcolor="red"') for l in modified_lines]
    print("- Fixed attribute label font color.")
    
    
    modified_lines_final = modified_lines_2
    write_file(output_file_path, modified_lines_final)
    
print("\nPost-processing complete!")