"""MPI when mpi4py is installed, one process when it isn't."""


class SerialComm:
    """The parts of an mpi4py communicator erftools uses, for a single process."""

    def Get_rank(self):
        return 0

    def Get_size(self):
        return 1

    def Barrier(self):
        pass


def comm_world():
    """mpi4py's COMM_WORLD, or a SerialComm when mpi4py isn't installed."""
    try:
        from mpi4py import MPI
    except ImportError:
        return SerialComm()
    return MPI.COMM_WORLD
