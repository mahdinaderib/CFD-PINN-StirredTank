"""
Project: CFD-PINN-StirredTank
Module: src.cfd_tools.fluent_data_wrapper

Description:
contains tools for data transformations related to the CFD solver

Reference:
"Accelerated and data-efficient flow prediction in stirred tanks via physics-informed learning"
Authors: Mahdi Naderibeni, Liang Wu, David M.J. Tax

Author: M.Naderibeni
Created: 04 May 2026
"""


import pandas as pd
import numpy as np
import sys
import struct
import os
from scipy.io import savemat

def ip_to_csv(input_path="./non_binary_interpolation_output_from_ansysy.ip",
                               output_path="spreadsheet_of_the_data.csv"):
    """
    a data wrapper to convert ansys fluent data to spreadsheet

    Args:
        input_path (str): is the path to a .ip file exported from ansys interpolation non-binary
        output_path (str): path to the output file!

    Returns:
        a dataframe of the output file

    Raises:
         -
    Examples:
        input file: 
            3
            3
            2027108
            11
            pressure
            epsilon
            k
            mp-1
            mp-2
            x-velocity-1
            y-velocity-1
            z-velocity-1
            x-velocity-2
            y-velocity-2
            z-velocity-2
            (
            )
            .
            .
            .
            (
            )
    """     

    with open(input_path, "r") as file:
        lines = file.readlines()
    # print("len(lines): ", len(lines))
    # Extract metadata
    num_coords = int(lines[0].strip())  # Number of coordinate dimensions (3)
    _ = int(lines[1].strip())           # Possibly interpolation type (not used)
    num_points = int(lines[2].strip())  # Number of data points
    num_vars = int(lines[3].strip())    # Number of variables (excluding coordinates)
    total_columns = num_coords + num_vars  # Total values per data point

    # Extract variable names
    variables = [lines[i].strip() for i in range(4, 4 + num_vars)]
    coordinate_names = ["x", "y", "z"]  # Assuming 3D coordinates
    column_names = coordinate_names + variables  # Base variable names

    # Read the data block, handling parentheses properly
    all_columns_array=np.empty((num_points, 0))
    for j, column_name in enumerate(column_names):
        column_data = []
        for line in lines[4 + num_vars+j*num_points+j: 4 + num_vars+(j+1)*num_points+j]:
            row = line.strip()
            if row.startswith("("):  # Remove leading '('
                row = row[1:]
            if row.endswith(")"):  # Remove trailing ')'
                # print(row)
                row = None#row[:-1]
            if row:
                column_data.append([float(row)])
        # print(len(column_data), column_data[0], column_data[-1])
        all_columns_array = np.hstack((all_columns_array,  np.array(column_data)))
    
    print(all_columns_array.shape)
    # Reshape data into a DataFrame
    df = pd.DataFrame(all_columns_array, columns=column_names)
    # df.to_csv(output_csv, index=False)
    df.to_csv(output_path, index=False, float_format="%.17e")  # Ensures 17 decimal places in scientific notation
    print(f"csv file: {output_path} created successfully!")
    
    df[['x', 'y', 'z']].to_csv(output_path+".coords", index=False, float_format="%.17e")
    print(f"csv file: {output_path} created successfully!")    
    return df


def csv_to_ip(input_file_path, output_file_path):
    """Does the reverse of the ip_to_csv function!"""
    df = pd.read_csv(input_file_path)
    # Create the formatted text file
    with open(output_file_path, "w") as f:
        # f.write(header_content)  # Write the header
        # Write header
        f.write("3\n")
        f.write("3\n")
        f.write(f"{df.shape[0]}\n")  # Number of rows
        f.write(f"{df.shape[1] - 3}\n")  # Number of variables (excluding first 3 columns)
        for col in df.columns[3:]:
            f.write(f"{col}\n")
        for col in df.columns:
            f.write("(")
            for value in df[col].values:

                f.write(f"{value:.17e}\n")  # Scientific notation with 6 decimal places

            f.write(")\n")

    print(f"ansys fluent interpolation file: {output_file_path} created successfully!")



def csv_to_ip_binary(input_file_path, output_file_path):
    """Converts CSV data to a binary format suitable for ANSYS Fluent interpolation."""
    df = pd.read_csv(input_file_path)
    
    with open(output_file_path, "wb") as f:
        # Write header as binary integers
        f.write(struct.pack("i", 3))  # First line
        f.write(struct.pack("i", 3))  # Second line
        f.write(struct.pack("i", df.shape[0]))  # Number of rows
        f.write(struct.pack("i", df.shape[1] - 3))  # Number of variables (excluding first 3 columns)
        
        # Write column names
        for col in df.columns[3:]:
            f.write(col.encode('utf-8') + b'\n')
        
        # Write data
        for col in df.columns:
            f.write(b'(')
            for value in df[col].values:
                f.write(struct.pack("d", value))  # Write as double precision float
            f.write(b')\n')
    
    print(f"ANSYS Fluent interpolation binary file: {output_file_path} created successfully!")


def export_slice(dir0, csv_file_name):
    in_path = os.path.join(dir0, csv_file_name)

    eps = 0.02

    df = pd.read_csv(in_path)
    # Filter rows based on the condition
    # filters abs(x-y)<0.02

    output_keys=["Points:0", "Points:1", "Points:2", 'phase-1-vof', 'phase-1-x-velocity', 'phase-1-y-velocity', 'phase-1-z-velocity', 'phase-2-vof', 'phase-2-x-velocity', 'phase-2-y-velocity', 
                'phase-2-z-velocity', 'Pressure',  "TurbulentDissipation","TurbulentEnergyKinetic", 'absolute-pressure']# 'Pressure' "absolute-pressure"
    df = df[output_keys]

    filtered_df = df[abs(df["Points:0"] - df["Points:2"]) < eps]
    filtered_df.to_csv(os.path.join(dir0,"xz_"+csv_file_name), index=False)

    filtered_df = df[abs(df["Points:0"]) < eps]
    filtered_df.to_csv(os.path.join(dir0,"z_"+csv_file_name), index=False)        

    filtered_df = df[abs(df["Points:2"]) < eps]
    filtered_df.to_csv(os.path.join(dir0,"x_"+csv_file_name), index=False)        


def ip_to_mat(input_dir,
                               output_dir, N_subsampled_points=100000):
    """
    a data wrapper to convert ansys fluent data to mat files.

        Args:
            input_dir (str): is the directory of the folder that contains .ip files exported from ansys interpolation non-binary
            output_path (str): path to the output file!
            N_samples (int): is the number of sub-sampled points among the elements of the grid.

        Returns:
            a dataframe of the output file

        Raises:
            -
        Examples:
            input file: 
                3
                3
                2027108
                11
                pressure
                epsilon
                k
                mp-1
                mp-2
                x-velocity-1
                y-velocity-1
                z-velocity-1
                x-velocity-2
                y-velocity-2
                z-velocity-2
                (
                )
                .
                .
                .
                (
                )
        """     

    data_file_names = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
    
    for data_file_name in data_file_names:
        rpm = float(data_file_name.split('_')[0].split('r')[0])
        h = float(data_file_name.split('_')[1].split('h')[0])
    
        with open(os.path.join(input_dir, data_file_name), "r") as file:
            lines = file.readlines()
        # print("len(lines): ", len(lines))
        # Extract metadata
        num_coords = int(lines[0].strip())  # Number of coordinate dimensions (3)
        _ = int(lines[1].strip())           # Possibly interpolation type (not used)
        num_points = int(lines[2].strip())  # Number of data points
        num_vars = int(lines[3].strip())    # Number of variables (excluding coordinates)
        total_columns = num_coords + num_vars  # Total values per data point

        # Extract variable names
        variables = [lines[i].strip() for i in range(4, 4 + num_vars)]
        coordinate_names = ["x", "y", "z"]  # Assuming 3D coordinates
        column_names = coordinate_names + variables  # Base variable names

        # sample the index of cells that are going to be included.

        np.random.seed(42)
        idx = np.random.choice(num_points, N_subsampled_points , replace=False)
        idx.sort()        
        # Read the data block, handling parentheses properly
        all_columns_array=np.empty((N_subsampled_points, 0))
        for j, column_name in enumerate(column_names):
            column_data = []
            for line in lines[4 + num_vars+j*num_points+j: 4 + num_vars+(j+1)*num_points+j]:
                row = line.strip()
                if row.startswith("("):  # Remove leading '('
                    row = row[1:]
                if row.endswith(")"):  # Remove trailing ')'
                    # print(row)
                    row = None#row[:-1]
                if row:
                    column_data.append([float(row)])
            # print(len(column_data), column_data[0], column_data[-1])
            all_columns_array = np.hstack((all_columns_array,  np.array(column_data)[idx]))
        
        print(all_columns_array.shape)
        # Reshape data into a DataFrame
        df = pd.DataFrame(all_columns_array, columns=column_names)

        data_dict = {}
        data_dict.update({"stirring_rate":rpm, "liquid_height":h})
        data_dict.update({col: df[col].values.reshape(-1, 1) for col in df.columns})
        # for col in subset_df.columns:
        #     print(subset_df[col].values.flatten().shape)
        #     print(subset_df[col].to_numpy().shape)
        #     print(subset_df[col].to_numpy().flatten().shape)
        
        file_name= '{}rpm_{}m.mat'.format(rpm, h)
        savemat(os.path.join(output_dir, file_name), data_dict)
        print(j, "\n Selected data saved to", file_name)

        del df, data_dict, all_columns_array, lines
        # # df.to_csv(output_csv, index=False)
        # df.to_csv(output_path, index=False, float_format="%.17e")  # Ensures 17 decimal places in scientific notation
        # print(f"csv file: {output_path} created successfully!")
        # return df


if __name__ == "__main__":
    
    dir = "../ip_files/"
    dir = "../models/model_name"
    ip_file_name = "pred_101.82472rpm_3.573618m.ip"
    csv_file_path = os.path.join(dir, ip_file_name+".csv")
    ip_file_path = os.path.join(dir, ip_file_name)
    df = ip_to_csv(ip_file_path, csv_file_path)
    
    mean = df['omega'].mean()
    std  = df['omega'].std()
    min_val = df['omega'].min()
    max_val = df['omega'].max()
    print(f"Mean: {mean}, Std: {std}, Min: {min_val}, Max: {max_val}")    

    # dir_models = 
    # model_name = 
    # csv_file_name = "pred_101.82472rpm_3.573618h.csv"
    # model_dir = os.path.join(dir_models, model_name)
    # csv_file_path = os.path.join(model_dir, "predictions", csv_file_name)
    # ip_file_path = os.path.join(model_dir, "predictions", csv_file_name+".ip")
    # csv_to_ip(csv_file_path, ip_file_path)
    # csv_to_ip_binary("./test.csv", "./test_binary.ip")
    
    # dir_ip = 
    # dir_mat = os.path.join(dir_ip, "mat_files")
    # ip_to_mat(dir_ip, dir_mat , 100000)
