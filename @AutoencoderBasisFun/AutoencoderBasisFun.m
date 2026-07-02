classdef (InferiorClasses = {?dlnetwork}) AutoencoderBasisFun < handle
    % AutoencoderDeep is an object-oriented implementation of a deep
    % Autoencoders combined with basis functions which can be applied to
    % multi-channel time-series data sets. The hyperparameters are defined
    % in a struct. All the functions
    % associated with this class are postfixed with "AEB".
    %
    % Author :
    %    Anika Terbuch
    %
    % History :
    % \change{1.0.0}{15-Apr-2022}{Original}
    % \change{2.0.0}{12-Dec-2022} inverse variance weighted training
    %  --------------------------------------------------
    % (c) 2022, Anika Terbuch
    %  Chair of Automation, University of Leoben, Austria
    %  email: automation@unileoben.ac.at
    %  url: automation.unileoben.ac.at
    %  --------------------------------------------------
    %
    %
    % constant properties
    properties(Constant)
        % versioning
        Version = '1.1.0'
        Description={['This object was created with the class' ...
            'AutoencoderBasisFun which is an object-oriented implementation' ...
            'of autoencoders with basis functions in the decoder.']}

    end

    % private properties - can be viewed from outside but not changed
    properties(SetAccess=protected)
        % boolean which indicates if the object was trained or not
        Trained
        % struct of hyperparameters
        Hyperparameters
        % matrix of basis functions - rows: number of basis functions,
        % columns - number of coefficients
        BasisFunctions
    end

    % hidden properties
    properties(Hidden, SetAccess=protected)
        % Networks:
        % dlnetwork network which forms the encoder
        EncoderNet
        % training data -
        % path to the (sub-)site-folder with the training-data in it
        DataTrain
    end


    % public methods
    methods
        function obj=AutoencoderBasisFun()
            % AutoencoderDeep constructor of the class
            % constructor of the class AutoencoderDeep

            % set a struct of default values for the hyperparameters -
            % later they can be changed using the function
            % setHyperparametersAED and passing name-value pairs to it
            obj.setDefaultHyperparametersAEB();
            % the property trained keeps track if the object was allready
            % trained (property value is chnged to true). At initialization
            % it is set to false
            obj.Trained=false;
        end

    end

    %% signatures for methods implemented externally
    % public methods
    methods
        % function to change the hyperparameters in the hyperparameter
        % struct with name value pairs as input
        setHyperparametersAEB(obj, varargin);
    end

    % abstract methods which require data ingestion tailored to the use
    % case
    methods(Abstract)

        % trains  the encoder and decoder  simultaneously
        % desired functionality:
        % data ingestion from a path to a cell array, where each cell
        % corresponds to a sample; call of the function trainAndSetUp()
        % which trains the encoder and decoder simultaneously
        % the data needs to be stored in a cell array, each cell has the
        % dimensions {nrFeatures, nrTimesteps}
        trainAEB(obj,pathToData);
        % encoding followed by the decoding
        % desired functionality:
        % data ingestion from a path to a cell array; each cell contains a
        % sample;
        % call of the function reconstructionAED
        [reconstructedOutput,latentRepresentation,originalInput]=...
            predictAEB(obj,pathToData);

    end

    methods(Hidden)
        % this functions are used to perform hyperparameter optimization
        % when calling this methods the data ingestion is done prior to
        % them and not at the instanciation of each object to reduce the
        % runtime of the hyperparameter optimization

        % method for training the AED with beforehand data ingestion
        setUpAndTrainAEB(obj,data,basisFun)
        % encoding and decoding for inputs of varying length with
        % berforehand data ingestion
        [latentRepresentation, reconstructedOutput,failedRec, originalInput]=...
            reconstructionAED(obj,data)
    end

    % private methods - internal use not accessable by the user
    methods(Access=protected)
        % get a struct with default values for the hyperparameters
        setDefaultHyperparametersAED(obj);
        % creates the neural network which forms the encoder
        % according to the hyperparameters
        setUpEncoderAEB(obj);
        % calculating the gradient - different loss functions
        trainingLoopAED(obj,data,filenames, gradientFunction, basisFun);
        % encoding
        latentRepresentation=encodingAED(obj,data);
    end

    methods(Static, Hidden)
        % converts layer array into dlnetwork
        dlNetwork= layerArray2dlnetwork(layerArray);

        % cost function for the variational autoencoder
        [encoderGradients, decoderGradients] = ...
            gradientsRecErrAndKL(encoderNet, decoderNet, x, weighingKL)
        % calculates the gradients of an aeb
        [encoderGradients] = gradientsRecErr(encoderNet, x, basisFun,inverseVarianceWeighting)
        % cost function one-norm
        [encoderGradients] = gradientsRecErrOneNorm(encoderNet, x, basisFun,weighting)


        % performs the reparametriziaton trick (VAE)
        [latentRepresentation, zMean, zLogvar] = ...
            samplingVAE(encoderNet, data, trained)

        reconstructedBf = applyBasisFun(latentRep, basisFun)
        % calculates the ELBO-loss (minimizing training objective of the
        % VAE)
        [elbo, elboLossTest] = ELBOloss(x, xPred, zMean, zLogvar, weightingKL)
        % converts the number of cells which form a mini-batch to a
        % dl-array
        % - in the time domain
        [cellOfDlArrays, numIterations] = ...
            varSeqLen2dlarray(XData, miniBatchSize, executionEnvironment)
        % applies the basis functions to the passed latent representation
        decoding=applyBasis(latentRepresentation, basisFunctions)

        % applies the inverse variance weighted training
        weightedError = inverseVarianceWeighting(data,prediction)

        % applies the weighting with the inverse of the mean absolute error
        weightedError = inverseMeanAbsoluteErrorWeighting(data,prediction)

        % applies the weighting with the inverse of the IQR (channelwise)
        weightedError = inverseIQRErrorWeighting(data,prediction)
    end

    methods(Static, Hidden)
        % to evaluate parametrized AutoencoderDeep during HPO (one norm or
        % error)
        [reconstructionErrorPerSample, reconstructionErrorPerSampleNormalized, ...
            reconstructionError, reconstructionErrorPerChannel,...
            reconstructionErrorPerChannelNormalized] = ...
            reconstructionErrorPerSampleAEDvariableLength(X,reconstructedX)

        [reconstructionErrorPerSample, reconstructionErrorPerSampleNormalized,...
            reconstructionError, reconstructionErrorPerChannel,...
            reconstructionErrorPerChannelNormalized] = ...
            squaredReconstructionErrorPerSampleAEDvariableLength(originalInput,reconstructedOutput)

    end
end

