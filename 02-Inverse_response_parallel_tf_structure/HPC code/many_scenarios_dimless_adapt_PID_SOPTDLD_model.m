%% Code used to adapt a warm-started policy generated using PID control.
%% Case Study 3 --> Second-order process dynamics with inverse response (SOPTDLD).
%% Name: Edward Bras
%% Date: 2024-09-05
clc;clearvars -except ans;close all;
rng(1)

%% Specify whether cold connections are relevant
param.U = 'NNN'; % do not include cold connections

%% set interval between reported step numbers 
param.reportingVec = 1000:1000:1e6;      

tic % start measuring wall time

%% start parallel pool, 2022-10-17
% myPool = parpool('local'); 

%% average reward hyperparameters
param.avgRAlpha = 0.5;                        % learning rate used to update the average reward 
param.avgR = 0;                               % initialize average reward 

%% initialise actor and critic networks
% load warm-started control policy
warm_start_string = "Progr_NN_dt_01_xi_07.mat";
B = load(warm_start_string);
actor.NN = B.NN;  
actor.NN.stdDev_defined = 0.005;        % standard deviation used when sampling exploratory actions  

% Load soft active region section of actor network
load("soft_active_region_initial.mat");

SIG.NN.alpha = 0.9;                     % learning rate for sigmoid section of the policy 
SIG.NN.stdDev_defined = 0.005;          % standard deviation added to outputs of the sigmoid network   

% initialize critic parameters 
low_centre_scaled = -1;
high_centre_scaled = 1;
critic = createCriticFromScratch(low_centre_scaled,high_centre_scaled);       

%% Below parameters are only applicable to tanh activation in the soft active region
% parameters for tanh output layer activation
param.tanhPar.a = 1; % absolute value of maximum and minimum of tanh activation function
param.tanhPar.c = 2; % "steepness" of tanh activation function

%% initialize number of nodes that are warm started
actor.NN.k_hidden_warm = actor.NN.k_hidden;     % set warm hidden nodes equal to total number of hidden nodes 
critic.NN.k_hidden_warm = critic.NN.k_hidden;   % set warm hidden nodes equal to total number of hidden nodes  
SIG.NN.k_hidden_warm = SIG.NN.k_hidden;         % set warm hidden nodes equal to total number of hidden nodes 

%% load structures containing pre- and postprocessing information for states and actions
% load preprocessing- and postprocessing data
state_scaling_string = "Progr_state_scaling_dt_01_xi_07.mat";
action_scaling_string = "Progr_action_scaling_dt_01_xi_07.mat";

load(state_scaling_string);  % state scaling
load(action_scaling_string); % action scaling

param.PS_actions = PS_actions;
param.PS_states = PS_states;

%% Define time region of interest
% define time limit to be the same as the number of time steps used to
% so that the step scale for all dynamic responses correspond to the time 
% scale used
timeLimit = 1000;

%% define model parameters
param.t_63 = 1;    % t63 time used to scale the speed of process response
param.K_2 = 1;     % gain of parallel process 2

param.phi_0 = 0;   % set fraction dead time
param.phi_1 = 0.1; % fraction time constant one

param.phi_3 = -0.7; % set fraction lead time constant

param.phi_2 = param.t_63 - param.phi_0 - param.phi_1 + param.phi_3; % calculate fraction time constant two

param.zero_location = -1/param.phi_3; % location of zero in overall transfer function

param.K_1 = (param.K_2*param.phi_1 - param.phi_3*param.K_2)/(param.phi_3-param.phi_2); % gain of parallel process 1

param.Kp = param.K_1 + param.K_2; % overall process gain

param.scale_Kp = 1/param.Kp;

%% initialise states
% RL agent
param.I_SS = 0; % steady-state integral error
param.D_SS = 0; % steady-state derivative of CV

% model states
param.Y_SS = 0; % steady-state model output
param.Y_1_SS = 0; % steady-state output of parallel process 1

% initial controller action
a_SS = 0; % initial value of controller action

param.SP = param.Y_SS;           % set point

%% target action offset allowed for exploration purposes 
param.explorationStepVec = 1:1000:1e6; % time interval beween two successive exploratory changes in integral error 

param.minExpl = a_SS - 0.01;     
param.maxExpl = a_SS + 0.01;    
param.Point_A = -3;             
param.Point_B = 3;              
param.numLoops = 1000;          
param.Tolerance = 0.01;         

%% RL agent training settings
param.sampling_period = 0.05;       % execution period of the controller
param.nmberOfSteps = 10000;         % total number of simulated time steps (measured in increments of one)
param.Tf = round(param.nmberOfSteps/param.sampling_period); % number of controller executions (Tf) is the number of (increment one) time steps divided by the sampling period
fprintf('\n# Training steps per agent (round(#steps/Ts)) = %d\n',param.Tf);

%% PID controller tuning parameters
% IMC PID tuning parameters
param.tau_c = 1; % desired closed-loop time constant
param.Kp_scaled = param.Kp*param.scale_Kp; % scaled gain

param.Kc = (1/param.Kp_scaled)*(param.phi_1 + param.phi_2 - param.phi_3)/(param.tau_c + param.phi_0);
param.TI = param.phi_1 + param.phi_2 - param.phi_3;
param.Td = ( param.phi_1*param.phi_2 - (param.phi_1 + param.phi_2 - param.phi_3)*param.phi_3 )/( param.phi_1 + param.phi_2 - param.phi_3 );
param.PID_bias = 0;

%% bounds for reward scaling
R_bounds.low = 0;                         % low bound for squared error reward function
R_bounds.high = 1;                        % high bound for squared error reward function

%% create FIFO queue for dead time
lag = param.phi_0 + (param.sampling_period/2); % 1.5; 
lag_k = round(lag/param.sampling_period);
lagVector = zeros(lag_k,1);
lagVector(:,1) = a_SS;

%% specify SP sampling
% parameters used for SP selection
abs_max_SP = 1; 
spSample.setPoint_low = 0; %-1*abs_max_SP;
spSample.setPoint_high = abs_max_SP;
spSample.nmberTimes = 20; 
spSample.stepLim = 1; % step size constraint incorporated on 2024-12-04
 
%% initialize the resolution at which policies must be saved (2022-10-17)
Policies.savingInterval = 100; % after how many successive controller executions should each policy be saved
Policies.nmberIntervals = param.Tf/Policies.savingInterval; % the number of policies that should be saved
Policies.savingSteps = Policies.savingInterval.*(1:1:Policies.nmberIntervals); % vector containing the instances of controller execution for which policies must be saved

%% initialize the resolution at which agent experience must be saved
Experience.savingInterval = 1;  % after how many successive controller executions should each experience data set be saved
Experience.nmberIntervals = param.Tf/Experience.savingInterval; % the number of agent experience data sets that should be saved
Experience.savingSteps = Experience.savingInterval.*(1:1:Experience.nmberIntervals); % vector containing the instances of controller execution for which experience must be saved

%% initialize counters and levels for the actor learning rate
nmberOfStepSizeLevels = 10;     % number of step size levels to consider
low_stepSizeBound = 0;          % lower bound for step sizes
first_entry = 5e-4;             % gradient of the geometric series used for learning rates 
arg = 1.4;                      % constant ratio

hyperparameterValues = [low_stepSizeBound,first_entry*arg.^(0:nmberOfStepSizeLevels-1)]; % step sizes at which to conduct training

%% define eligibility trace vectors
param.actor_lambda = 0;  % actor trace-decay parameter

% actor
param.trace_actor_hidden = zeros(size(actor.NN.hidden_layer_parameters,1),size(actor.NN.hidden_layer_parameters,2)); % eligibility trace for hidden layer parameters
param.trace_actor_output = zeros(size(actor.NN.output_layer_parameters,1),size(actor.NN.output_layer_parameters,2)); % eligibility trace for output layer parameters

% %% specify dynamic model parameter schedules
% param.kb = 1;
% param.ke = param.Tf;
% 
% % schedule for gain adjustment
% param.Kp_low = param.Kp;
% param.Kp_high = 10*param.Kp;
% param.m_Kp = ( param.Kp_high - param.Kp_low )/( param.ke - param.kb );
% param.c_Kp = param.Kp_low - param.m_Kp*param.kb;
% 
% param.Kp_sched = @(k) param.m_Kp*k + param.c_Kp; % straight line schedule for process gain
% 
% % parameters used for random Kp selection
% abs_max_Kp_dev = 0.5;
% KpSample.Kp_low = param.Kp - 1*abs_max_Kp_dev;
% KpSample.Kp_high = param.Kp + abs_max_Kp_dev;
% KpSample.nmberTimes = 10;
% 
% param.Kp_Flag = 0;
% param.Kp_linear_Flag = 0;
% param.Kp_random_Flag = 1;
% 
% % schedule for time constant adjustment
% param.tau_low = 1;
% param.tau_high = 10;
% param.m_tau = ( param.tau_high - param.tau_low )/( param.ke - param.kb );
% param.c_tau = param.tau_low - param.m_tau*param.kb;
% 
% param.tau_sched = @(k) param.m_tau*k + param.c_tau;
% 
% % parameters used for random tau selection
% abs_max_tau_dev = 10;
% tauSample.tau_low = 1;% - 1*abs_max_tau_dev;
% tauSample.tau_high = 1 + abs_max_tau_dev;
% tauSample.nmberTimes = 10;
% 
% param.tau_Flag = 0;
% param.tau_linear_Flag = 0;
% param.tau_random_Flag = 1;
% 
% % schedule for damping coefficient adjustment
% param.xi_low = param.xi;
% param.xi_high = 10*param.xi;
% param.m_xi = ( param.xi_high - param.xi_low )/( param.ke - param.kb );
% param.c_xi = param.xi_low - param.m_xi*param.kb;
% 
% param.xi_sched = @(k) param.m_xi*k + param.c_xi;
% 
% abs_max_xi_dev = 5;
% xiSample.xi_low = param.xi;
% xiSample.xi_high = param.xi + abs_max_xi_dev;
% xiSample.nmberTimes = 10;
% 
% param.xi_Flag = 0;
% param.xi_linear_Flag = 0;
% param.xi_random_Flag = 0;

numberScenarios = 1; % number of scenarios to consider

seed_offset = 0; % number added to "scenarioCntr"

for scenarioCntr = 1:1:numberScenarios

    fprintf('\n Scenario # %d.\n',scenarioCntr);
    
    %% train the agents
    for hyperparameterCntr = 1:nmberOfStepSizeLevels
        rng(scenarioCntr+seed_offset);  % rng(scenarioCntr+2); % rng(scenarioCntr+1);                                                                                                                                                                                                                            %rng(1); % default random number stream on all workers 
        [example_agentExperience,example_Policy,p_out,example_Critic,example_SIG] = ...
            trainFunction(actor,SIG,critic,...
            param,R_bounds,spSample,Policies,...
            hyperparameterValues(hyperparameterCntr),Experience,lagVector);
        out_Policies(hyperparameterCntr) = example_Policy;
        out_Critics(hyperparameterCntr) = example_Critic; % store value function 
        out_agent_Experience(hyperparameterCntr) = example_agentExperience;
        out_SIG(hyperparameterCntr) = example_SIG; % output from sigmoid portion of policy 
        p_outputs(hyperparameterCntr) = p_out; % eligibility traces
        
    end

    %% save training data for all cases
    if scenarioCntr == 1
        %% initialize variables used to store results of the different training scenarios
        all_scenarios_out_Policies = cell(numberScenarios,1);   % initialize variable saving policies
        all_scenarios_out_Critics = cell(numberScenarios,1);    % initialize variable saving value functions
        all_scenarios_out_Experience = cell(numberScenarios,1); % initialize variable saving agent experiences
        all_scenarios_out_SIG = cell(numberScenarios,1);        % initialize variable saving soft active region
        all_scenarios_p_outputs = cell(numberScenarios,1);      % initialize variable saving modelling parameters and eligibility traces

        %% allocate first entries
        all_scenarios_out_Policies{scenarioCntr} = out_Policies(1:1:nmberOfStepSizeLevels); % save policies
        all_scenarios_out_Critics{scenarioCntr} = out_Critics(1:1:nmberOfStepSizeLevels); % save value function
        all_scenarios_out_Experience{scenarioCntr} = out_agent_Experience(1:1:nmberOfStepSizeLevels); % save agent's experiences
        all_scenarios_out_SIG{scenarioCntr} = out_SIG(1:1:nmberOfStepSizeLevels);  % save soft active region
        all_scenarios_p_outputs{scenarioCntr} = p_outputs(1:1:nmberOfStepSizeLevels); % save modelling parameters and eligibility traces
    else
        all_scenarios_out_Policies{scenarioCntr} = out_Policies(1:1:nmberOfStepSizeLevels); % save policies
        all_scenarios_out_Critics{scenarioCntr} = out_Critics(1:1:nmberOfStepSizeLevels); % save value function
        all_scenarios_out_Experience{scenarioCntr} = out_agent_Experience(1:1:nmberOfStepSizeLevels); % save agent's experiences
        all_scenarios_out_SIG{scenarioCntr} = out_SIG(1:1:nmberOfStepSizeLevels);  % save soft active region
        all_scenarios_p_outputs{scenarioCntr} = p_outputs(1:1:nmberOfStepSizeLevels); % save modelling parameters and eligibility traces
    end

end

%%
delete(myPool)

batch_3_progr_xi_07_phi_01_single_prob.all_R_data_test = cell(numberScenarios,nmberOfStepSizeLevels);

for j = 1:1:nmberOfStepSizeLevels % learning rate counter
    for i = 1:1:numberScenarios % scenario counter
        batch_3_progr_xi_07_phi_01_single_prob.all_R_data_test{i,j}(:) = all_scenarios_out_Experience{i, 1}(j).R;
    end
end

% add parameter logging to output data
batch_3_progr_xi_07_phi_01_single_prob.logging.phi_0_entered = sprintf('phi_0 = %.1f', param.Dimless_dead_time);
batch_3_progr_xi_07_phi_01_single_prob.logging.xi_entered = sprintf('xi = %.1f', param.xi);

batch_3_progr_xi_07_phi_01_single_prob.logging.warm_start_string = warm_start_string;
batch_3_progr_xi_07_phi_01_single_prob.logging.state_scaling_string = state_scaling_string;
batch_3_progr_xi_07_phi_01_single_prob.logging.action_scaling_string = action_scaling_string;
batch_3_progr_xi_07_phi_01_single_prob.logging.seed_offset = seed_offset;

% % save data
% filename = '/scratch3/20068530/batch_3_progr_xi_07_phi_01_single_prob.mat';
% save(filename,'batch_3_progr_xi_07_phi_01_single_prob',"-v7.3");

toc 

%% functions 
% training function
function [out_agentExperience,outPol,p,outCrit,out_SIG] = trainFunction(actor,SIG,critic,p,R_bounds,spSample,Policies,stepSize,Experience,lagVector) 
    actor.NN.alpha = stepSize; % set step size (learning rate) 
    for epCntr = 1:1:1 % continuous training applied - episode counter kept at one
        currentTimeStamp = 1; % initialize time instance counter
        %% clear states and action
        clear State_1
        clear State_2
        clear State_3
        clear x_sol % clear result of bisection on integral error 
        %% select first state components
        State_1(currentTimeStamp) = 0; % feedback error (SP = CV_ss at k = 0)
        State_2(currentTimeStamp) = 0; % integral error
        State_3(currentTimeStamp) = 0; % derivative of CV
    
        %% sample SPs
        % determine SP changes and times of these changes
        spSample.sampleTimes = round(linspace(1,p.Tf,spSample.nmberTimes)); % evenly spaced set points
        spSample = step_constrained_SP_sampling(spSample); % sample set points with constrained step size

%         % determine Kp changes and times of these changes (only used if Kp_random_Flag = 1)
%         KpSample.sampleTimes = randi([1,p.Tf],1,KpSample.nmberTimes);
%         KpSample.Kp_samples = KpSample.Kp_low + (KpSample.Kp_high - KpSample.Kp_low)*rand(1,KpSample.nmberTimes);
% 
%         % determine tau changes and times of these changes (only used if tau_random_Flag = 1)
%         tauSample.sampleTimes = randi([1,p.Tf],1,tauSample.nmberTimes);
%         tauSample.tau_samples = tauSample.tau_low + (tauSample.tau_high - tauSample.tau_low)*rand(1,tauSample.nmberTimes);
% 
%         % determine xi changes and times of these changes (only used if xi_random_Flag = 1)
%         xiSample.sampleTimes = randi([1,p.Tf],1,xiSample.nmberTimes);
%         xiSample.xi_samples = xiSample.xi_low + (xiSample.xi_high - xiSample.xi_low)*rand(1,xiSample.nmberTimes);

        %% start loop through steps
        for stepCntr = 1:1:p.Tf
            % assign sampled SP changes
            for i = 1:1:size(spSample.sampleTimes,2)
                if spSample.sampleTimes(i) == currentTimeStamp
                    p.SP = spSample.SP_samples(i);
                end

            end

            true_storedState_1(currentTimeStamp) = State_1(currentTimeStamp); % store the feedback error
            true_storedState_2(currentTimeStamp) = State_2(currentTimeStamp); % store the integral error
            true_storedState_3(currentTimeStamp) = State_3(currentTimeStamp); % store the derivative of the CV
    
            % scale states
            [currentStatesScaled,~]= mapminmax('apply',[State_1(currentTimeStamp),State_2(currentTimeStamp),State_3(currentTimeStamp)]',p.PS_states); % scale inputs
            State_1(currentTimeStamp) = currentStatesScaled(1);
            State_2(currentTimeStamp) = currentStatesScaled(2);
            State_3(currentTimeStamp) = currentStatesScaled(3);

            %% calculate PID controller action (u_PID)
            u_PID = p.Kc*(true_storedState_1(currentTimeStamp) + (1/p.TI)*true_storedState_2(currentTimeStamp) - p.Td*true_storedState_3(currentTimeStamp)) + p.PID_bias;  

            %% Evaluate actor network sections
            % evaluate controller action section
            [action,~,~,~,div_Flag] = evaluate_ReLU_tanh_three_inputs_one_output(actor.NN,State_1(currentTimeStamp),State_2(currentTimeStamp),State_3(currentTimeStamp));
    
            % scale control action back to actual numerical value
            [true_Us,~] = mapminmax('reverse',action,p.PS_actions);
            u_RL = true_Us(1); % scale control action to true numerical value
    
            % evaluate soft active region section
            [h,~,~] = RBF_tanh_evaluateActor(SIG.NN,p,State_1(currentTimeStamp),State_2(currentTimeStamp),p.tanhPar);  % obtain soft active region output 
            SAMPLE = mvnrnd([h;u_RL],[SIG.NN.stdDev_defined^2 0; 0 actor.NN.stdDev_defined^2],1); % sample actions from multivariate Gaussian policy 
            sampled_h = SAMPLE(1);      % extract sample from soft active region (h applied) 
            sampled_u_RL = SAMPLE(2);   % extract sample from controller action section (u_RL applied)
            u_C = sampled_h*sampled_u_RL + (1-sampled_h)*u_PID; % apply control action as a weighted sum of controller action section and analytical PID control
            
            %% perform scaling for sampling period (i.e., simulated time for transition from k to (k + 1))
            start = currentTimeStamp*p.sampling_period;
            stop = (currentTimeStamp + 1)*p.sampling_period;
    
            %% obtain new outputs from the dynamic model
            if currentTimeStamp > 1
                p.crntModelCoordinate_Y = p.nxtModelCoordinate_Y;
                p.crntModelCoordinate_Y_1 = p.nxtModelCoordinate_Y_1;
                p.crntModelCoordinate_IntErr = p.nxtModelCoordinate_IntErr;

                p.crntModelCoordinate_CVDeriv = p.nxtModelCoordinate_scaledCVDeriv;
    
            elseif currentTimeStamp == 1
                p.crntModelCoordinate_Y = p.Y_SS;
                p.crntModelCoordinate_Y_1 = p.Y_1_SS;
                p.crntModelCoordinate_IntErr = p.I_SS;

                p.crntModelCoordinate_CVDeriv = p.D_SS;
    
            end

            % update FIFO queue
            lagVector = circshift(lagVector,1);
            lagVector(1,1) = u_C;
            true_action_lagged = lagVector(end,1);
            
%             % adjust process parameters if required
%             
%             % process gain adjustment
%             if p.Kp_Flag == 1 && p.Kp_linear_Flag == 1
%                 p.Kp = p.Kp_sched(currentTimeStamp);
%             elseif p.Kp_Flag == 1 && p.Kp_random_Flag == 1
%                 % assign sampled Kp changes
%                 for i = 1:1:size(KpSample.sampleTimes,2)
%                     if KpSample.sampleTimes(i) == currentTimeStamp
%                         p.Kp = KpSample.Kp_samples(i);
%                     end
% 
%                 end
%             end
% 
%             % time constant adjustment
%             if p.tau_Flag == 1 && p.tau_linear_Flag == 1
%                 p.tau = p.tau_sched(currentTimeStamp);
%             elseif p.tau_Flag == 1 && p.tau_random_Flag == 1
%                 % assign sampled tau changes
%                 for i = 1:1:size(tauSample.sampleTimes,2)
%                     if tauSample.sampleTimes(i) == currentTimeStamp
%                         p.tau = tauSample.tau_samples(i);
%                     end
% 
%                 end
%             end
% 
%             % damping coefficient adjustment
%             if p.xi_Flag == 1 && p.xi_linear_Flag == 1
%                 p.xi = p.xi_sched(currentTimeStamp);
%             elseif p.xi_Flag == 1 && p.xi_random_Flag == 1
%                 % assign sampled xi changes
%                 for i = 1:1:size(xiSample.sampleTimes,2)
%                     if xiSample.sampleTimes(i) == currentTimeStamp
%                         p.xi = xiSample.xi_samples;
%                     end
%                 end
%             end

            % obtain process outputs
            resolution = 1000;
            nxtTimeSpan = linspace(start,stop,resolution);
            [t,Output] = ode45(@(t,x) Dimless_ODE_set_parallel_structure_with_I(t,x,p,true_action_lagged,p.SP),nxtTimeSpan,[p.crntModelCoordinate_Y,p.crntModelCoordinate_Y_1,p.crntModelCoordinate_IntErr]');

            p.nxtModelCoordinate_Y = Output(end,1);
            p.nxtModelCoordinate_Y_1 = Output(end,2);
            p.nxtModelCoordinate_IntErr = Output(end,3);

            % calculate scaled CV
            p.nxtModelCoordinate_Y_scaled = p.scale_Kp*p.nxtModelCoordinate_Y;

            % calculate scaled dCV/dt
            CV_scaled_trajectory = p.scale_Kp*Output(:,1);
            dCVdt_scaled_trajectory = diff(CV_scaled_trajectory)./diff(t);
            p.nxtModelCoordinate_scaledCVDeriv = dCVdt_scaled_trajectory(end,1);

            %% obtain E(t), integral error, and derivative of CV (RL agent's states)
            true_nxtState_1(currentTimeStamp) = p.SP - p.nxtModelCoordinate_Y_scaled;      % feedback error
            true_nxtState_2(currentTimeStamp) = p.nxtModelCoordinate_IntErr;        % integral error
            true_nxtState_3(currentTimeStamp) = p.nxtModelCoordinate_scaledCVDeriv;       % derivative of CV

            % scale states
            [nxtStatesScaled,~] = mapminmax('apply',[true_nxtState_1(currentTimeStamp),true_nxtState_2(currentTimeStamp),true_nxtState_3(currentTimeStamp)]',p.PS_states); % scale inputs
            nxtState_1(currentTimeStamp) = nxtStatesScaled(1);
            nxtState_2(currentTimeStamp) = nxtStatesScaled(2);
            nxtState_3(currentTimeStamp) = nxtStatesScaled(3);

            %% calculate reward signal
            R = -1*true_nxtState_1(currentTimeStamp)^2; 
            R = scaleRewards(R,R_bounds); 
            
            %% update critic and actor parameters
            % update state-value function
            [critic.NN,temporal_diff,~,p,State_2(currentTimeStamp)] = RBF_TD_0(critic.NN,State_1(currentTimeStamp),State_2(currentTimeStamp),State_3(currentTimeStamp),nxtState_1(currentTimeStamp),nxtState_2(currentTimeStamp),nxtState_3(currentTimeStamp),p,R,currentTimeStamp,actor); % update the critic network 
            % update controller action section of policy function
            [actor.NN,p] = ActorbackProp_Three_States_ReLU_tanh_EL_traces(actor.NN,State_1(currentTimeStamp),State_2(currentTimeStamp),State_3(currentTimeStamp),temporal_diff,sampled_u_RL,p);                                                                                      % backpropagation function updated so that action applied is used during the backward pass 
            % update soft active region section of policy function
            SIG.NN = RBF_tanh_ActorbackProp(SIG.NN,State_1(currentTimeStamp),State_2(currentTimeStamp),p,temporal_diff,sampled_h,p.tanhPar);                                                                                        % backpropagation for sigmoid part of policy 
  
            %% store training data
            agentExperience.avgR(stepCntr) = p.avgR; % average reward 
            agentExperience.R(stepCntr) = R;
            agentExperience.State_1(stepCntr) = true_storedState_1(currentTimeStamp);
            agentExperience.State_2(stepCntr) = true_storedState_2(currentTimeStamp);
            agentExperience.State_3(stepCntr) = true_storedState_3(currentTimeStamp);
            
            agentExperience.scaledState_2(stepCntr) = State_2(currentTimeStamp); 
            agentExperience.u_RL(stepCntr) = u_RL;
            agentExperience.h_sampled(stepCntr) = sampled_h; % store output of soft active region  
            agentExperience.u_C_lagged(stepCntr) = true_action_lagged; % store control action applied to the RL environment
            agentExperience.SP(stepCntr) = p.SP;
            agentExperience.PID_output(stepCntr) = u_PID;  % save output from PID controller 

            agentExperience.Y(stepCntr) = p.nxtModelCoordinate_Y; % CV
            agentExperience.Y_1(stepCntr) = p.nxtModelCoordinate_Y_1; % Y1
            agentExperience.Y_scaled(stepCntr) = p.nxtModelCoordinate_Y_scaled; % CV scaled to ensure unit gain

            agentExperience.Kp(stepCntr) = p.Kp;
%             agentExperience.xi(stepCntr) = p.xi;

            % indicate whether the algorithm has diverged at a given actor
            % learning rate
            if div_Flag == 0
                agentExperience.divState = 'Safe';
            elseif div_Flag == 1
                agentExperience.divState = 'Div';
            end

            %% save policy if required based on predefined interval between saved policies. (Critic parameters are saved using the same interval).
            for polCntr = 1:1:size(Policies.savingSteps,2) % loop through the episode numbers that should be saved
                if Policies.savingSteps(polCntr) == stepCntr % check whether the current policy should be saved
                    outPol.NN{1,polCntr} = actor.NN;   % save the selected policy
                    outCrit.NN{1,polCntr} = critic.NN; % save critic network
                    out_SIG.NN{1,polCntr} = SIG.NN; % save each soft active region section of the agent's policy
                end 
                
            end 

            %% save agentExperience if required based on predefined interval between saved policies (2022-10-27)
            for ExperienceCntr = 1:1:size(Experience.savingSteps,2) % loop through the episode numbers that should be saved
                if Experience.savingSteps(ExperienceCntr) == stepCntr % check whether the current training data should be saved
                    out_agentExperience.avgR(stepCntr) = agentExperience.avgR(stepCntr); % average reward 
                    out_agentExperience.R(stepCntr) = agentExperience.R(stepCntr); 
                    out_agentExperience.State_1(stepCntr) = agentExperience.State_1(stepCntr); 
                    out_agentExperience.State_2(stepCntr) = agentExperience.State_2(stepCntr); 
                    out_agentExperience.State_3(stepCntr) = agentExperience.State_3(stepCntr);

                    out_agentExperience.scaledState_2(stepCntr) = agentExperience.scaledState_2(stepCntr); % changed 
                    out_agentExperience.u_RL(stepCntr) = agentExperience.u_RL(stepCntr); 
                    out_agentExperience.h_sampled(stepCntr) = agentExperience.h_sampled(stepCntr); 
                    out_agentExperience.u_C_lagged(stepCntr) = agentExperience.u_C_lagged(stepCntr);
                    out_agentExperience.SP(stepCntr) = agentExperience.SP(stepCntr); 
                    out_agentExperience.PID_output(stepCntr) = agentExperience.PID_output(stepCntr); 

                    out_agentExperience.Y(stepCntr) = agentExperience.Y(stepCntr);
                    out_agentExperience.Y_1(stepCntr) = agentExperience.Y_1(stepCntr);
                    agentExperience.Y_scaled(stepCntr) = agentExperience.Y_scaled(stepCntr);


                    out_agentExperience.Kp(stepCntr) = agentExperience.Kp(stepCntr);
%                     out_agentExperience.xi(stepCntr) = agentExperience.xi(stepCntr);

                    out_agentExperience.divState = agentExperience.divState;
                    
                end 
                
            end 
    
            %% increment time stamp with 1
            currentTimeStamp = currentTimeStamp + 1;
    
            %% update state S <- S_nxt
            State_1(currentTimeStamp) = true_nxtState_1(currentTimeStamp - 1); % time stamp updated in previous line of code
            State_2(currentTimeStamp) = true_nxtState_2(currentTimeStamp - 1);
            State_3(currentTimeStamp) = true_nxtState_3(currentTimeStamp - 1);

            if ismember(currentTimeStamp,p.reportingVec)
                fprintf('%d\n',currentTimeStamp) % provide an update on training progress 
            end

        end % end loop through steps

    end % end loop through episodes

end

% function to scale rewards
function reward_scaled = scaleRewards(R,R_bounds)
    reward_scaled = ( R - R_bounds.low )/...
        ( R_bounds.high - R_bounds.low );
end

% bisection function used during non-updating transitions
function x_sol = bisection_on_integral_error(NN,State_1,yCoordinate,State_3,Point_A,Point_B,numLoops,Tolerance) 
% mybisectionFunc:  Find the x-coordinate corresponding to a specified
% y-coordinate using the bisection method.
% Edward Bras, 2023-03-03
    for cntr = 1:1:numLoops
        x_sol = (Point_A+Point_B)/2; % average of lower and upper bounds

        [term_1,~,~] = evaluate_ReLU_tanh_three_inputs_one_output(NN,State_1,Point_A,State_3);
        [term_2,~,~] = evaluate_ReLU_tanh_three_inputs_one_output(NN,State_1,x_sol,State_3);

        term_3 = term_2;             

        [term_4,~,~] = evaluate_ReLU_tanh_three_inputs_one_output(NN,State_1,Point_B,State_3);

        product_lower = ( term_1 - yCoordinate )*( term_2 - yCoordinate ); % product for first interval
        product_upper = ( term_3 - yCoordinate )*( term_4 - yCoordinate ); % product for second interval
        if product_lower < 0 
            Point_B = x_sol; % shift upper bound to the end of first interval
        elseif product_upper < 0
            Point_A = x_sol; % shift lower bound to the end of the first interval
        end
        if (Point_B - Point_A) <= Tolerance % break out of loop 
            %fprintf('tolerance break\n')
            break
        end 
    end % end number of iterations
    
end

%% FUNCTIONS FOR NN CRITIC
% backpropagation function for actor
function [NN,temporal_diff,Adjustments,p,State_2] = RBF_TD_0(NN,State_1,State_2,State_3,nxtState_1,nxtState_2,nxtState_3,p,R,currentTimeStamp,actor) 

    [temporal_diff,yrnj,p,State_2] = calculateTemporalDiff(NN,p,State_1,State_2,State_3,nxtState_1,nxtState_2,nxtState_3,R,currentTimeStamp,actor); % calculate the current temporal difference error

    % BACKWARD PASS BEGIN
    % loop though the neurons in the output layer
    for j_output_bw = 1:1:NN.k_output
        %% add backward computation
        % calculate the derivative of the activation function
        % evaluated at the output of the linear combiner of the
        % final network layer
        if NN.activation_type == 1

            dfdz_outer_mu_z = NN.linearActM;    % linear activation function

        elseif NN.activation_type == 2

            dfdz_outer_mu_z = NN.a*(1/(1+exp(-1*NN.a*z_rnj_outer(j_output_bw))))*(1 - (1/(1+exp(-1*NN.a*z_rnj_outer(j_output_bw)))));

        else
            dfdz_outer_mu_z = NN.linearActM; % set default as linear activation
        end % end calculation of output node derivative

        %% NOTE: Standard deviation squared purposefully not included in denominator
        % calculate the partial derivative of the loss with respect
        % to zLnj for the last network layer (L)
        delta_Lnj = 1*dfdz_outer_mu_z; % temporal difference error included at update step (2023-05-24)

    end % end backward pass through output layer

    p.U = 'YNN'; % indicate that a third observed state needs to be used during backpropagation
    [NN,Adjustments] = update_critic_parameters_three_states(NN,...
        State_1,State_2,State_3,delta_Lnj,p,...
        temporal_diff,yrnj,0); % calculate hidden layer gradients and update all parameters of the RBFNN

end % end backpropagation function

% evaluate the approximated value function at the current state
function [V_S,yrnj] = evaluateRBFCritic(NN,p,State_1,State_2,State_3)  

    % FORWARD PASS BEGIN
    % loop through the network layers
    for r = 1:1:NN.L

        yrnj = evaluateRBFhiddenlayer_three_states(NN,State_1,State_2,State_3,p.U,0); % evaluate the output from the RBF hidden layer 

        % loop through the neurons in the output layer
        for j_output_fw = 1:1:NN.k_output
            %% add forward computations
            % compute the output of the linear combiner at the jth
            % neuron in layer r at time instant (training sample) n
            z_rnj_outer(j_output_fw) = ...
                NN.output_layer_parameters(:)'*...
                [1;( yrnj(1:1:NN.k_hidden) )'];

            % compute the output after passing the result through
            % the activation function 
            if NN.activation_type == 1
                yrnj_output =   NN.linearActM*z_rnj_outer; % linear activation (unbounded outputs);  

            elseif NN.activation_type == 2
                yrnj_output = 1/(1 + exp(-1*NN.a*z_rnj_hidden(j_hidden_fw)));

            else 
                yrnj_output =   NN.linearActM*z_rnj_outer; % set default as linear activation

            end % end activation of output node   

            V_S = yrnj_output;

        end % end loop through the neurons in the output layer

    end % end loop through the number of network layers

    % FORWARD PASS END
            
end

function [temporal_diff,yrnj,p,State_2] = calculateTemporalDiff(NN,p,State_1,State_2,State_3,nxtState_1,nxtState_2,nxtState_3,R,currentTimeStamp,actor) % updated 
    [V_S_crnt,yrnj] = evaluateRBFCritic(NN,p,State_1,State_2,State_3);          % evaluate current state-value 
    [V_S_nxt,~] = evaluateRBFCritic(NN,p,nxtState_1,nxtState_2,nxtState_3);     % evaluate next state-value 
    if ismember(currentTimeStamp,p.explorationStepVec)
        temporal_diff = 0; % do not update parameters 
        State_2 = search_for_new_integral_error(State_1,State_3,actor,p);
        p.nxtModelCoordinate_IntErr = State_2; % set starting value for integral error calculation 
    else
        temporal_diff = R - p.avgR + V_S_nxt - V_S_crnt; % calculate the temporal difference in the average reward setting 
    end
        p = updateAverageReward(p,temporal_diff); % update the approximated average reward
end

% function used to find the new integral error at a step change in the
% artificial state (non-updating transition)
function State_2 = search_for_new_integral_error(State_1,State_3,actor,p)
    yCoordinate = p.minExpl + (p.maxExpl - p.minExpl)*rand(1,1); % search for policy output close to initial steady state 
    scaledErrorCoord = State_1;
    scaledCVDERIVCoord = State_3;
    x_sol = bisection_on_integral_error(actor.NN,scaledErrorCoord,yCoordinate,scaledCVDERIVCoord,p.Point_A,p.Point_B,p.numLoops,p.Tolerance); % find new integral error value  
    if x_sol == (p.Point_A + p.Point_B)/2
        State_2 = 0; % if no solution, reset state to [0,0] 
    else
        State_2 = x_sol; %*(p.upperIntErrBound - p.lowerIntErrBound)+p.lowerIntErrBound; % save new initial state 
    
    end

end

% function used to update the average reward 
function p = updateAverageReward(p,temporal_diff)
    p.avgR = p.avgR + p.avgRAlpha*temporal_diff; % update for average reward 
end

%% function for the implementation of a soft active region with RBF hidden 
%% layer activation and tanh output layer activation
% function used to obtain an action at the current state
% State_1 = error, State_2 = integral of error
function [Action,yrnj,z_rnj_outer] = RBF_tanh_evaluateActor(NN,p,State_1,State_2,tanhPar)

    % FORWARD PASS BEGIN
    % loop through the network layers
    for r = 1:1:NN.L

        yrnj = evaluateRBFhiddenlayer_001(NN,State_1,State_2,p.U,1); % evaluate the output from the RBF hidden layer 

        % loop through the neurons in the output layer
        for j_output_fw = 1:1:NN.k_output
            %% add forward computations
            % compute the output of the linear combiner at the jth
            % neuron in layer r at time instant (training sample) n
            z_rnj_outer(j_output_fw) = ...
                NN.output_layer_parameters(:)'*...
                [1;( yrnj(1:1:NN.k_hidden) )'];

            %yrnj_output = exp(-1*z_rnj_outer(j_output_fw))/( 1 + exp(-1*z_rnj_outer(j_output_fw)) ); % activation function for output node 

            yrnj_output = tanhPar.a*tanh(tanhPar.c*z_rnj_outer(j_output_fw));
            Action = yrnj_output;

        end % end loop through the neurons in the output layer

    end % end loop through the number of network layers

    % FORWARD PASS END
            
end

% backpropagation function for soft-active region of actor network
function [NN,Adjustments] = RBF_tanh_ActorbackProp(NN,State_1,State_2,p,temporal_diff,sampled_h,tanhPar) 

    [yrnj_output_BEFORE_SAMPLING,yrnj,z_rnj_outer] = RBF_tanh_evaluateActor(NN,p,State_1,State_2,tanhPar); 
    yrnj_output = sampled_h; 

    % BACKWARD PASS BEGIN
    % loop though the neurons in the output layer
    for j_output_bw = 1:1:NN.k_output
        %% add backward computation
        % calculate the derivative of the activation function
        % evaluated at the output of the linear combiner of the
        % final network layer
        dfdz_outer_mu_z = tanhPar.a*tanhPar.c*( sech(tanhPar.c*z_rnj_outer(j_output_bw)) )^2;

        %% NOTE: Standard deviation squared purposefully not included in denominator
        dprobdmu = +1*( ( yrnj_output - yrnj_output_BEFORE_SAMPLING ) );

        % calculate the partial derivative of the loss with respect
        % to zLnj for the last network layer (L)
        % calculate delta_Lnj = dprobdmu*dfdz_outer_mu_z by
        delta_Lnj = dprobdmu*dfdz_outer_mu_z;

    end % end backward pass through output layer

    [NN,Adjustments] = hidden_layer_gradients_and_update_all_parameters_001(NN,...
        State_1,State_2,delta_Lnj,p,...
        temporal_diff,yrnj,1); % calculate hidden layer gradients and update all parameters of the soft active region section of the agent's policy 
    NN.output_layer_parameters(1) = 0; % do not update output layer bias parameter

end % end backpropagation function

% function used to initialize critic parameters 
function critic = createCriticFromScratch(c_L,c_H)
    % Initialize RBFNN critic 
    critic.NN.k_output = 1;                     % number of neurons in the output layer
    critic.NN.alpha = 0.5;%1e-5;                % step size for network training
    critic.NN.L = 2;                            % number of layers (excluding the input layer)
    critic.NN.linearActM = 1;
    critic.NN.activation_type = 1;
    
    critic.NN.dont_adjust_output_bias = 0; % set equal to one if output layer bias must remain constant 
    critic.NN.linearRBF = 0; % set equal to one if only heights of RBFs must be adjusted 
    
    cube_root_of_num_hidden = 4; % root of the number of hidden nodes 
    critic.NN.k_hidden = cube_root_of_num_hidden^3; % number of hidden nodes
    critic.NN.hidden_layer_parameters = zeros(3,(cube_root_of_num_hidden)^3); % matrix containing hidden layer parameters 
    error_dim = linspace(c_L,c_H,cube_root_of_num_hidden); % number of error coordinates 
    int_error_dim = linspace(c_L,c_H,cube_root_of_num_hidden); % number of integral error coordinates 
    CV_deriv_dim = linspace(c_L,c_H,cube_root_of_num_hidden); % number of CV derivative coordinates
    [ERR,intERR,CVDER] = ndgrid(error_dim,int_error_dim,CV_deriv_dim); % create a grid of basis function locations 
    aa = reshape(ERR,1,( cube_root_of_num_hidden )^3); % change error coordinates to a row vector 
    bb = reshape(intERR,1,( cube_root_of_num_hidden )^3); % change integral error coordinates to a row vector 
    cc = reshape(CVDER,1,( cube_root_of_num_hidden )^3);  % change dCV/dt coordinates to a row vector
    critic.NN.hidden_layer_parameters(1,:) = 20*ones(1,cube_root_of_num_hidden^3); 
    critic.NN.hidden_layer_parameters(2,:) = aa; % populate initial centre locations for error 
    critic.NN.hidden_layer_parameters(3,:) = bb; % populate initial centre locations for integral error 
    critic.NN.hidden_layer_parameters(4,:) = cc; % populate initial centre locations for derivative of CV
    
    % initialize all parameters of the output layer
    critic.NN.output_layer_parameters = 0.01*rand(( critic.NN.k_hidden+1 ),1);

end