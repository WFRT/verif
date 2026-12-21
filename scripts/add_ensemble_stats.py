import os
import sys
import numpy as np
import matplotlib.pylab as mpl
import argparse
import verif.util
import verif.metric
import netCDF4
import shutil
import scipy.interpolate


def main():
    parser = argparse.ArgumentParser(description='This program adds pre-computed ensemble statistics to a Verif file. It also renames variables using an older convention, if needed.')
    parser.add_argument('file', help='Input file')

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)

    args = parser.parse_args()

    # Make a copy, in case the append corrupts the file (shouldn't happen)
    filename_backup = args.file + ".tmp"
    shutil.copy(args.file, filename_backup)

    with netCDF4.Dataset(args.file, 'a') as file:
        # Rename variables
        print("Renaming variables...")
        if "crps" in file.variables:
            file.renameVariable("crps", "ensemble_crps")
        if "ens-mean" in file.variables:
            file.renameVariable("ens-mean", "ensemble_mean")
        if "ens-std" in file.variables:
            file.renameVariable("ens-std", "ensemble_std")
        if "ens-var" in file.variables:
            file.renameVariable("ens-var", "ensemble_sample_variance")

        if "ensemble" not in file.variables:
            print(f"File does not have ensemble, cannot compute ensemble statistics.")
        else:
            ensemble = file.variables["ensemble"][:]
            num_members = ensemble.shape[-1]

            if "ensemble_variance" in file.variables and "ensemble_sample_variance" not in file.variables:
                file.renameVariable("ensemble_variance", "ensemble_sample_variance")

            # Compute CRPS
            print("Recomputing ensemble_crps...")
            if "ensemble_crps" not in file.variables:
                file.createvariable("ensemble_crps", "f4", ("time", "leadtime", "location"))

            crps = verif.metric.FCrps.compute_crps(ensemble, file.variables["obs"][:])
            num_valid_members = np.sum(~np.isnan(ensemble), axis=3)
            crps[num_valid_members != num_members] = np.nan
            file.variables["ensemble_crps"][:] = crps

            # Compute ensemble moments
            print("Recomputing ensemble moments...")
            fields = ["ensemble_mean" , "ensemble_sample_variance"]
            for field in fields:
                if field not in file.variables:
                    file.createVariable(field, "f4", ("time", "leadtime", "location"))

            ens_mean = np.nanmean(ensemble, axis=3)
            file.variables["ensemble_mean"][:] = ens_mean
            file.variables["ensemble_sample_variance"][:] = np.nanvar(ensemble, axis=3, ddof=1)

        print("Adding analysis field...")
        if "analysis" not in file.variables:
            var = file.createVariable("analysis", "f4", ("time", "leadtime", "location"))
        else:
            var = file.variables["analysis"]
        analysis = np.nan * np.zeros(var.shape, np.float32)
        fcst = file.variables["fcst"][:]
        frts = file.variables["time"][:]
        first_leadtime = file.variables["leadtime"][0] * 3600
        analysis_valid_times = frts + first_leadtime

        a, b = np.meshgrid(frts, np.array(file.variables["leadtime"][:] * 3600))
        valid_times = a + b
        valid_times = valid_times.transpose()
        for _t, valid_time in enumerate(frts):
            Itimes, Ileadtimes = np.where(valid_times == valid_time)
            for i in range(len(Itimes)):
                analysis[Itimes[i], Ileadtimes[i], :] = fcst[_t, 0, :]

        var[:] = analysis

    os.remove(filename_backup)


if __name__ == "__main__":
    main()
