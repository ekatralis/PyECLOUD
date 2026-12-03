import argparse
import os
from PyECLOUD import sec_emission_model_cos_low_ener as sem_cle
from PyECLOUD import sec_emission_model_flat_low_ener as sem_fle
from PyECLOUD import sec_emission_model_ECLOUD as sem_ECLOUD
import numpy as np
import pylab as pl
import xobjects as xo

parser = argparse.ArgumentParser()
parser.add_argument('-o', help='Path where to save the figures')
parser.add_argument('--noshow', action='store_true')
args = parser.parse_args()

# PYECLOUD_USE_GPU=1 runs the ECLOUD model on the GPU, as in the simulations (the low-energy models are CPU-only)
context = xo.ContextCupy() if os.environ.get('PYECLOUD_USE_GPU') == '1' else xo.context_default

E_vect = np.linspace(0., 1000., 20000)

delta_vec_cle, ref_frac_vec_le = sem_cle.yield_fun2(E_vect, 1., 332., 1., 0.7, 1.35)
delta_vec_fle, ref_frac_vec_fle = sem_fle.yield_fun2(E_vect, 1., 332., 1., 0.7)
delta_vec_ecl, ref_frac_vec_ecl = sem_ECLOUD.yield_fun2(
    context.nparray_to_context_array(E_vect), 1., 332., 1., 0.7, 35, 1.35, context=context)
assert isinstance(delta_vec_ecl, context.nplike_array_type)
delta_vec_ecl = context.nparray_from_context_array(delta_vec_ecl)

pl.close('all')
pl.plot(E_vect, delta_vec_cle)
pl.plot(E_vect, delta_vec_fle)
pl.plot(E_vect, delta_vec_ecl)
if args.o:
    os.makedirs(os.path.dirname(args.o) or '.', exist_ok=True)
    for num in pl.get_fignums():
        pl.figure(num).savefig(args.o + '_%i.png' % num)
if not args.noshow:
    pl.show()
