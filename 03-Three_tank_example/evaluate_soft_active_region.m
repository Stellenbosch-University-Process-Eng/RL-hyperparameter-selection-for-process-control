%% function for the implementation of a soft active region with RBF hidden 
%% layer activation and tanh output layer activation
% function used to obtain an action at the current state
% State_1 = error, State_2 = integral of error
function [Action,yrnj,z_rnj_outer] = evaluate_soft_active_region(NN,p,State_1,State_2,tanhPar)

    % FORWARD PASS BEGIN
    % loop through the network layers
    for r = 1:1:NN.L

        yrnj = evaluateRBFhiddenlayer(NN,State_1,State_2); % evaluate the output from the RBF hidden layer 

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