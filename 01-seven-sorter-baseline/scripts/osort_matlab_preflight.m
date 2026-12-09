output = struct('matlab_version',version,'signal_available',exist('butter','file')==2,'statistics_available',exist('chi2inv','file')==2);
output.signal_license = license('test','Signal_Toolbox');
output.statistics_license = license('test','Statistics_Toolbox');
[b,a]=butter(4,[300 3000]/15000); y=filtfilt(b,a,randn(30000,1));
output.signal_execution_passed=all(isfinite(y));
output.statistics_execution_passed=isfinite(chi2inv(.95,10));
assert(output.signal_execution_passed && output.statistics_execution_passed);
fid=fopen(fullfile('reports',['osort_matlab_preflight_' getenv('SLURM_JOB_ID') '.json']),'w');
fprintf(fid,'%s\n',jsonencode(output)); fclose(fid); disp(output);
