"""ReadGFS_3DData_UVW, kept for code that imports it: it was a copy of the GFS reader that took
only pressure-level messages but still paired fields from different levels.  It is now the GFS
reader itself (ReadGFSDataAndWriteERF_IC.ReadGFS_3DData)."""
from erftools.preprocessing.gfs.ReadGFSDataAndWriteERF_IC import ReadGFS_3DData as ReadGFS_3DData_UVW  # noqa: F401
