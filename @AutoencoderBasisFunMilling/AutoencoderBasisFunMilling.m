classdef (InferiorClasses = {?dlnetwork}) AutoencoderBasisFunMilling < AutoencoderBasisFun
    % This class inherits from the class AutoencoderDeep and extends it
    % with the functions needed for data-preprocessing and data-ingestion,
    % which are application dependant.
    %
    % Author :
    %    Anika Terbuch
    %
    % History :
    % \change{1.0.0}{31-Mar-2022}{Original}

    %  --------------------------------------------------
    % (c) 2022, Anika Terbuch
    %  Chair of Automation, University of Leoben, Austria
    %  email: automation@unileoben.ac.at
    %  url: automation.unileoben.ac.at
    %  --------------------------------------------------

    properties(Hidden, Access=private)
        % percentage of data used for training
        SplitTrain;
    end



    % public methods
    methods

        function obj = AutoencoderBasisFunMilling()
            obj@AutoencoderBasisFun();
        end

        % trains the encoder and decoder simultaneously
        trainAEB(obj,pathToData, filename, splitTrain,basisFunctions);

        % encoding followed by the decoding
        [reconstructedOutput,latentRepresentation,originalInput]=...
            predictAEB(obj,pathToData, filename);

    end

    methods(Static, Access=private)
        % data ingestion, each sample stored in a cell of a cell array
        [dataCell, dataTest]=...
        generateAEBInputMilling(pathToData, filename, splitTrain);


    end

   
end

