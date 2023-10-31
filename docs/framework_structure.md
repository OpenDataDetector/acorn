# Framework Structure

The framework is structured as follows:

- `examples` - contains examples of how to use the framework. Each example is a self-contained directory that contains a set of configuration files. The examples are described in more detail below.
- `gnn4itk_cf/core` - contains the core functionality of the framework, including the `train`, `infer`, and `eval` scripts.
- `gnn4itk_cf/stages` - contains the stages that can be used in the framework. Stages are the building blocks of the framework, and can be combined to create pipelines. Stages are implemented as python classes, and are located in the `gnn4itk_cf/stages` directory. Stages are registered in the `gnn4itk_cf/stages/__init__.py` file, and can be used in the framework by specifying their name in the configuration file used.

## Flow of the Framework

<div align="center">
<figure>
  <a href="https://ibb.co/b76jbjn"><img src="https://i.ibb.co/pn16h6p/stage-simplified.jpg" alt="stage-simplified" border="0" width=500></a><br /><a target='_blank' href='https://imgbb.com/'>Diagram of a generic stage, with the three commands used to run the stage</a><br />
</figure>
</div>
