function hpc_osort_c14_diagnostic(channel0)
% UNVALIDATED until MATLAB licensing is restored. One-channel, first-30s
% execution diagnostic only; never report this as the full-C14 benchmark.
if nargin==0, channel0=0; end
root=fileparts(fileparts(mfilename('fullpath'))); cd(root);
spec=jsondecode(fileread(fullfile(root,'benchmarks/c14/dataset.json')));
assert(isscalar(channel0) && channel0==floor(channel0) && channel0>=0 && channel0<384);
assert(~ismember(channel0,spec.excluded_channel_ids_0_based));
rawfile=fullfile(root,spec.windows.first30s.raw_file);
info=dir(rawfile); assert(info.bytes==spec.windows.first30s.expected_bytes);
source=fullfile(root,'repos/upstream/osort-v4.1/osort-v4-rel');
pathsToAdd={'','code/continuous','code/continuous/neuralynx','code/continuous/txt', ...
 'code/sortingNew','code/sortingNew/projectionTest','code/sortingNew/model', ...
 'code/sortingNew/model/detection','code/sortingNew/evaluation','code/osortTextUI', ...
 'code/osortGUI','code/helpers','code/plotting','code/3rdParty/gabbiani', ...
 'code/3rdParty/MClust-3.5/ClusterQuality','code/3rdParty/neuralynxUnixAll/binaries', ...
 'code/3rdParty/cwtDetection'};
for i=1:numel(pathsToAdd), addpath(fullfile(source,pathsToAdd{i})); end
job=getenv('SLURM_JOB_ID'); assert(~isempty(job),'Use a Slurm compute job');
out=fullfile(root,'results',['osort_first30s_channel' num2str(channel0) '_' job]);
assert(~isfolder(out),'Refusing to overwrite existing diagnostic'); mkdir(out);
paths=struct('basePath',[out '/'],'pathRaw',[out '/raw/'], ...
 'pathOut',[out '/sort/'],'pathFigs',[out '/figs/'], ...
 'timestampspath',[out '/'],'patientID','C14_diagnostic');
mkdir(paths.pathRaw); mkdir(paths.pathOut); mkdir(paths.pathFigs);
% Preserve ADC counts: no undocumented conversion to microvolts is assumed.
raw=memmapfile(rawfile,'Format',{'int16',[384 900000],'samples'});
data=double(raw.Data.samples(channel0+1,:));
% Upstream MAT reader timestamps sample i at i/fs + offset. Set sample 1 to t=0.
timestartOffset=-1e6/30000;
save(fullfile(paths.pathRaw,['A' num2str(channel0+1) '.mat']),'data','timestartOffset','-v7.3');
clear raw data;
p=struct('rawFilePrefix','A','processedFilePrefix','A','rawFileVersion',5, ...
 'samplingFreq',30000,'tillBlocks',0,'doDetection',1,'doSorting',1, ...
 'doFigures',0,'noProjectionTest',1,'doRawGraphs',0,'doGroundNormalization',0, ...
 'displayFigures',0,'minNrSpikes',50,'blockNrRawFig',[], ...
 'outputFormat','png','thresholdMethod',1,'prewhiten',0, ...
 'defaultAlignMethod',3,'peakAlignMethod',1,'detectionMethod',1, ...
 'detectionParams',struct('kernelSize',18));
channels=channel0+1; threshold=5.002; % original example: energy threshold 5, negative alignment
[normChannels,p,channels]=StandaloneGUI_prepare([],0,p,channels,[],channels,[],[]);
save(fullfile(out,'adapter_config.mat'),'p','channel0','threshold','timestartOffset');
rng(42,'twister'); tic;
StandaloneGUI(paths,channels,threshold,normChannels,p);
elapsed=toc;
result=dir(fullfile(paths.pathOut,'**','*_sorted_new.mat'));
assert(~isempty(result),'Upstream returned without a sorted result');
save(fullfile(out,'diagnostic_completed.mat'),'elapsed','result');
fprintf('Diagnostic complete, not a full-C14 score: %s\n',out);
end
