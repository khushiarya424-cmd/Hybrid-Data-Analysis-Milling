function [latentRepresentation, reconstructedOutput,failedRec, input]=reconstructionAED(obj,data)
% AED, trained, evaluating data
%
% Purpose : This function performs the reconstruction of the data given in
% |data| with a trained AutoencoderDeep.
%
% Syntax :
%
% Input Parameters :
% -obj: AutoencoderDeep
% -data: data (cell array of time-series)
%
% Return Parameters :
%
% Description :
%
% Author :
%    Anika Terbuch
%
% History :
% \change{1.0}{16-Feb-2022}{Original}
%
% --------------------------------------------------
% (c) 2022, Anika Terbuch
% Chair of Automation, University of Leoben, Austria
% email: automation@unileoben.ac.at
% url: automation.unileoben.ac.at
% --------------------------------------------------
%
%%
failedRec=[];
% not for each point data available - skip points without data
cnt=1;

% iterate over the cells in data - convert cell into dlarray - perform
% encoding followed by decoding


% set up the basis functions
basisFun=obj.BasisFunctions;
dlBasis=dlarray(basisFun);
% bias-zero - no offset needed
bias = zeros(size(basisFun,1),1);


for i=1:length(data)
    % convert sample in dl-array with 'batch' size 1
    ithdl=dlarray(data{i},'CTB');

    %% Encoding
    % apply the trained encoder to the data to get the latent
    try
    ithLatentRepr=encodingAED(obj, ithdl);
        % convert dlarray to cell of cell array
    latentRepresentation{cnt}=squeeze(extractdata(ithLatentRepr));


    %% Decoding
    % apply the basisFunctions
    % multiply the output from the latent space times the basis functions
    % -> fullyconnect
    ithRec=fullyconnect(ithLatentRepr,dlBasis,bias);
    % convert from dl-array to cell of cell array
    reconstructedOutput{cnt}=squeeze(extractdata(ithRec));
    input{cnt}=data{i};
    cnt=cnt+1;
    
    catch
        failedRec(length(failedRec)+1)=i;
    end

end