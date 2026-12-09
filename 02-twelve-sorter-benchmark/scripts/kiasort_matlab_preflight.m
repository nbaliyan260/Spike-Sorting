function kiasort_matlab_preflight()
% Check the installed MATLAB runtime before allocating a C14 sorting job.
out = struct('matlab_version', version, 'release', version('-release'));
out.meets_documented_release = ~verLessThan('matlab', '9.11'); % R2021b
out.installed_products = ver;
features = {'Signal_Toolbox','Statistics_Toolbox','Distrib_Computing_Toolbox', ...
    'Image_Toolbox','Curve_Fitting_Toolbox','Neural_Network_Toolbox'};
for i = 1:numel(features)
    out.license_tests.(features{i}) = license('test', features{i});
end
out.python = pyenv;
out.python = struct('Version', char(out.python.Version), ...
    'Executable', char(out.python.Executable));
path = fullfile('reports', ['kiasort_matlab_preflight_' getenv('SLURM_JOB_ID') '.json']);
fid = fopen(path, 'w'); assert(fid ~= -1);
fprintf(fid, '%s\n', jsonencode(out)); fclose(fid);
disp(out);
assert(out.meets_documented_release, 'KIASORT documentation requires MATLAB R2021b or later.');
required = features([1 2 4 5 6]);
for i = 1:numel(required)
    assert(out.license_tests.(required{i}), ['Required toolbox unavailable: ' required{i}]);
end
disp('KIASORT_MATLAB_PREFLIGHT_PASSED');
end
