% training function
function [out_agentExperience,outPol,p,outCrit,out_SIG] = trainFunction(actor,SIG,critic,p,spSample,dvSample,Policies,stepSize,Experience,lagVector,modelFcn,exogenous,getdCVdt,getCVIndex,getIindex) 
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
        spSample.sampleTimes = round(linspace(100,p.Tf,spSample.nmberTimes)); %*round(linspace(1,p.Tf,spSample.nmberTimes)); % evenly spaced set points
        spSample = step_constrained_SP_sampling(spSample); % sample set points with constrained step size


        % determine DV changes and times of these changes
        dvSample.sampleTimes = round(linspace(500,p.Tf,dvSample.nmberTimes));
        dvSample.DV_samples = dvSample.DV_low + (dvSample.DV_high - dvSample.DV_low).*rand(dvSample.nmberTimes);


        %% start loop through steps
        for stepCntr = 1:1:p.Tf
            % assign sampled SP changes
            for i = 1:1:size(spSample.sampleTimes,2)
                if spSample.sampleTimes(i) == currentTimeStamp
                    p.SP = spSample.SP_samples(i);
                    exogenous.SP = p.SP; % set SP sent to dynamic model equal to applied SP
                end

            end

            % assign sampled DV changes
            for i = 1:1:size(dvSample.sampleTimes,2)
                if dvSample.sampleTimes(i) == currentTimeStamp
                    exogenous.xA_B = dvSample.DV_samples(i);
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
            [action,~,~,~,div_Flag] = evaluate_controller_action_section(actor.NN,State_1(currentTimeStamp),State_2(currentTimeStamp),State_3(currentTimeStamp));
    
            % scale control action back to actual numerical value
            [true_Us,~] = mapminmax('reverse',action,p.PS_actions); % scale control action to true numerical value
            u_RL = true_Us(1); 
    
            % evaluate soft active region section
            [h,~,~] = evaluate_soft_active_region(SIG.NN,p,State_1(currentTimeStamp),State_2(currentTimeStamp),p.tanhPar);  % obtain soft active region output 
            SAMPLE = mvnrnd([h;u_RL],[SIG.NN.stdDev_defined^2 0; 0 actor.NN.stdDev_defined^2],1); % sample actions from multivariate Gaussian policy 
            sampled_h = SAMPLE(1);      % extract sample from soft active region (h applied) 
            sampled_u_RL = SAMPLE(2);   % extract sample from controller action section (u_RL applied) 
            u_C = sampled_h*sampled_u_RL + (1-sampled_h)*u_PID; % apply control action as a weighted sum of controller action section and analytical PID control
            
            %% perform scaling for sampling period (i.e., simulated time for transition from k to (k + 1))
            start = currentTimeStamp*p.sampling_period;
            stop = (currentTimeStamp + 1)*p.sampling_period;
    
            %% obtain new outputs from the dynamic model
            if currentTimeStamp > 1
                p.crntModelCoordinate_X_1 = p.nxtModelCoordinate_X_1;
                p.crntModelCoordinate_X_2 = p.nxtModelCoordinate_X_2;
                p.crntModelCoordinate_Y = p.nxtModelCoordinate_Y;
                p.crntModelCoordinate_IntErr = p.nxtModelCoordinate_IntErr;

                p.crntModelCoordinate_CVDeriv = p.nxtModelCoordinate_CVDeriv;
    
            elseif currentTimeStamp == 1
                p.crntModelCoordinate_X_1 = p.X_1_SS;
                p.crntModelCoordinate_X_2 = p.X_2_SS;
                p.crntModelCoordinate_Y = p.Y_SS;
                p.crntModelCoordinate_IntErr = p.I_SS;

                p.crntModelCoordinate_CVDeriv = p.D_SS;
    
            end

            % update FIFO queue
            lagVector = circshift(lagVector,1);
            lagVector(1,1) = u_C;
            true_action_lagged = lagVector(end,1);

            % obtain process outputs
            X_crnt = [p.crntModelCoordinate_X_1,p.crntModelCoordinate_X_2,p.crntModelCoordinate_Y,p.crntModelCoordinate_IntErr]';
            [t,Output,true_action_lagged] = modelFcn(start,stop,X_crnt,true_action_lagged,exogenous);

            % assign indeces of model outputs
            CV_index = getCVIndex(X_crnt,exogenous);
            I_index = getIindex(X_crnt,exogenous);

            p.nxtModelCoordinate_X_1 = Output(end,1);
            p.nxtModelCoordinate_X_2 = Output(end,2);
            p.nxtModelCoordinate_Y = Output(end,CV_index);
            p.nxtModelCoordinate_IntErr = Output(end,I_index);

            % calculate dCV/dt
            p.nxtModelCoordinate_CVDeriv = getdCVdt(Output(end,:),true_action_lagged,exogenous);

            %% obtain E(t), integral error, and derivative of CV (RL agent's states)
            true_nxtState_1(currentTimeStamp) = p.SP - p.nxtModelCoordinate_Y;      % feedback error
            true_nxtState_2(currentTimeStamp) = p.nxtModelCoordinate_IntErr;        % integral error
            true_nxtState_3(currentTimeStamp) = p.nxtModelCoordinate_CVDeriv;       % derivative of CV

            % scale states
            [nxtStatesScaled,~] = mapminmax('apply',[true_nxtState_1(currentTimeStamp),true_nxtState_2(currentTimeStamp),true_nxtState_3(currentTimeStamp)]',p.PS_states); % scale inputs
            nxtState_1(currentTimeStamp) = nxtStatesScaled(1);
            nxtState_2(currentTimeStamp) = nxtStatesScaled(2);
            nxtState_3(currentTimeStamp) = nxtStatesScaled(3);

            %% calculate reward signal
            R = -1*true_nxtState_1(currentTimeStamp)^2;  
            
            %% update critic and actor parameters
            % update state-value function
            [critic.NN,temporal_diff,~,p,State_2(currentTimeStamp)] = TD_0(critic.NN,State_1(currentTimeStamp),State_2(currentTimeStamp),State_3(currentTimeStamp),nxtState_1(currentTimeStamp),nxtState_2(currentTimeStamp),nxtState_3(currentTimeStamp),p,R,currentTimeStamp,actor); % update the critic network 
            % update controller action section of policy function
            [actor.NN,p] = actorbackprop_controller_action_section(actor.NN,State_1(currentTimeStamp),State_2(currentTimeStamp),State_3(currentTimeStamp),temporal_diff,sampled_u_RL,p);                                                                                      % backpropagation function updated so that action applied is used during the backward pass 
            % update soft active region section of policy function
            SIG.NN = actorbackprop_soft_active_section(SIG.NN,State_1(currentTimeStamp),State_2(currentTimeStamp),p,temporal_diff,sampled_h,p.tanhPar);                                                                                        % backpropagation for sigmoid part of policy 
  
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
            agentExperience.DV(stepCntr) = exogenous.xA_B;
            agentExperience.PID_output(stepCntr) = u_PID;  % save output from PID controller 

            agentExperience.Y(stepCntr) = p.nxtModelCoordinate_Y;

            % indicate whether the algorithm has diverged at a given actor
            % learning rate
            if div_Flag == 0
                agentExperience.divState = 'Safe';
            elseif div_Flag == 1
                agentExperience.divState = 'Div';
            end


            %% save policy if required based on predefined interval between saved policies.  (Critic parameters are saved using the same interval). 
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
                    out_agentExperience.DV(stepCntr) = agentExperience.DV(stepCntr);
                    out_agentExperience.PID_output(stepCntr) = agentExperience.PID_output(stepCntr); 

                    out_agentExperience.Y(stepCntr) = agentExperience.Y(stepCntr);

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