#!/usr/bin/env python3
import json
import sys
import pandas as pd
import os

def main():
    if len(sys.argv) < 3:
        print("Usage: python generate_matrix.py <input_json_file> <output_excel_file>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]

    try:
        if not os.path.exists(input_file):
            print(f"Error: Input file {input_file} does not exist.")
            sys.exit(1)

        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # If data is a dictionary containing a list, try to extract the list
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, list):
                    data = value
                    break

        if not isinstance(data, list):
            print("Error: JSON data must be a list of objects.")
            sys.exit(1)
            
        df = pd.DataFrame(data)
        
        # Expected column order
        expected_columns = [
            "Title", "Authors", "Year", "arXiv URL", 
            "Research Problem/Question", "Methodology", 
            "Key Findings/Results", "Limitations", "Relevance to Topic"
        ]
        
        # Reorder columns that exist
        available_expected = [col for col in expected_columns if col in df.columns]
        other_columns = [col for col in df.columns if col not in expected_columns]
        df = df[available_expected + other_columns]
        
        # Make the Excel file slightly more formatted
        writer = pd.ExcelWriter(output_file, engine='openpyxl')
        df.to_excel(writer, index=False, sheet_name='Literature Matrix')
        
        # Auto-adjust column widths
        worksheet = writer.sheets['Literature Matrix']
        for idx, col in enumerate(df.columns):
            max_len = max(
                df[col].astype(str).map(len).max(),
                len(str(col))
            ) + 2
            # cap width to 50
            max_len = min(max_len, 50)
            worksheet.column_dimensions[chr(65 + idx)].width = max_len
            
        writer.close()
        print(f"Successfully generated Literature Matrix at {output_file}")
        
    except ImportError:
        print("Error: Missing required packages. Please run: pip install pandas openpyxl")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
