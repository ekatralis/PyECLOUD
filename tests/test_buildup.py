from pathlib import Path
import pickle
import shutil

import numpy as np
from numpy.testing import assert_allclose
import pytest
import xobjects as xo

from PyECLOUD import __version__
from PyECLOUD.buildup_simulation import BuildupSimulation
from PyECLOUD.sec_emission_model_accurate_low_ene import SEY_model_acc_low_ene


@pytest.mark.parametrize('track_method', ['Boris', 'BorisMultipole'])
def test_short_buildup(tmp_path, monkeypatch, track_method):
    inputs = Path(__file__).parent / 'fixtures' / 'buildup'
    for source in inputs.iterdir():
        shutil.copy2(source, tmp_path / source.name)
    monkeypatch.chdir(tmp_path)
    np.random.seed(12345)
    sim = BuildupSimulation(pyecl_input_folder=str(tmp_path), track_method=track_method)
    particles = sim.cloud_list[0].MP_e
    initial_count = particles.N_mp
    assert initial_count > 0
    initial_charge = particles.nel_mp[:initial_count].sum()
    initial_x = particles.x_mp[:initial_count].copy()
    sim.run(t_end_sim=5e-11)
    assert sim.beamtim.tt_curr >= 5e-11
    assert particles.N_mp == initial_count
    assert_allclose(particles.nel_mp[:particles.N_mp].sum(), initial_charge)
    assert np.any(particles.x_mp[:particles.N_mp] != initial_x)
    for component in ('x_mp', 'y_mp', 'vx_mp', 'vy_mp', 'vz_mp'):
        assert np.all(np.isfinite(getattr(particles, component)[:particles.N_mp]))
    assert np.all(np.isfinite(sim.spacech_ele.phi))
    log = (tmp_path / 'logfile.txt').read_text()
    assert f'PyECLOUD Version {__version__}' in log


def test_simulation_state_pickles(tmp_path, monkeypatch):
    # The simulation state saver and the checkpoints pickle the clouds; the compiled
    # kernels are dropped and rebuilt for the restored context
    inputs = Path(__file__).parent / 'fixtures' / 'buildup'
    for source in inputs.iterdir():
        shutil.copy2(source, tmp_path / source.name)
    monkeypatch.chdir(tmp_path)
    sim = BuildupSimulation(pyecl_input_folder=str(tmp_path))
    impact_man = pickle.loads(pickle.dumps(sim.cloud_list, protocol=-1))[0].impact_man
    assert impact_man.context is not sim.cloud_list[0].impact_man.context
    assert 'impact_hists' in impact_man._kernels


def test_sey_subclasses_default_to_cpu_context():
    assert SEY_model_acc_low_ene(Emax=300., del_max=1.7, R0=0.7).context is xo.context_default
